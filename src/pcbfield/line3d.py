"""Lines along z for Phase 3: a cross-section extruded into an FDTD model, and probes of V and I.

The cross-section from Phase 1 lies in x and y, and the line runs along z (design log, D-015):

- Across the line the box is closed, as in Phase 1: a "ground" side is an electric wall ("pec") and
  an "open" side a magnetic wall ("pmc"). Only the two ends of z have absorbing layers, which the
  traces and the dielectrics run through to the wall behind them.
- The cells along z are all dz long.
- The sections are symmetric about x = 0. A model may hold only the half at x >= 0, with a
  magnetic wall at x = 0 for a single trace or the even mode of a pair, and an electric wall for
  the odd mode.

The grid across the line is make_grid's, mirrored from its half at x >= 0, so the half and the full
model have exactly the same cells. Laplace solutions for the source and for reference values are
computed on the full grid.

V and I are measured like on a real line. V is the integral of E from the ground plane up to the
trace, and I follows from Ampere's law: the integral of H around the trace is the current through
the loop.
"""

from dataclasses import dataclass

import numpy as np

from pcbfield.cross_section import CrossSection
from pcbfield.fdtd_model import C0, ETA0, FdtdModel
from pcbfield.grid import Grid, make_grid
from pcbfield.laplace import LaplaceSolver

MM = 1e-3
DZ = 0.1 * MM  # length of the cells along the line

# Wall at x = 0 of a half model, and the walls for the kinds of sides of a CrossSection.
SYMMETRY_WALLS = {"none": None, "even": "pmc", "odd": "pec"}
SIDE_WALLS = {"ground": "pec", "open": "pmc"}

# No cell may be longer than a wavelength at the highest frequency divided by this, in its material.
CELLS_PER_WAVELENGTH = 20
# The highest frequency may be at most this fraction of the estimated cutoff of the box modes.
BOX_MODE_MARGIN = 0.8

# Suffixes of the two probes whose sum is the current of a trace.
HX, HY = ":hx", ":hy"


@dataclass(frozen=True)
class LineModel:
    """A cross-section extruded along z, with the full mirrored grid it was made from."""

    section: CrossSection  # both halves, symmetric about x = 0
    model: FdtdModel
    full_grid: Grid  # across the whole section, mirror symmetric about x = 0
    symmetry: str  # "none" for the full section, "even" or "odd" for the half at x >= 0
    first_column: int  # index in full_grid.x of the model's first grid line
    f_max: float  # Hz, highest frequency the model is meant for

    @property
    def grid(self):
        """The grid across the line of the model, a part of full_grid for a half model."""
        return Grid(self.model.lines[0], self.model.lines[1])


@dataclass(frozen=True)
class TraceNodes:
    """Grid lines of the model on which a trace lies: i0..i1 across, j0..j1 up."""

    i0: int
    i1: int
    j0: int
    j1: int
    center: int  # the grid line through the middle of the trace
    mirrored: bool  # the trace runs into the magnetic wall at x = 0: the model holds half of it


def mirrored_grid(section, finest, growth=1.2):
    """make_grid's lines at x >= 0, mirrored to x < 0.

    make_grid lays the lines between two edges from both ends to the middle, so x = 0, the middle of
    a symmetric section, is one of them, up to rounding. Mirroring makes the full grid exactly
    symmetric, so that a half model is exactly half of the full model.
    """
    grid = make_grid(section, finest, growth)
    tolerance = 1e-6 * finest
    right = grid.x[grid.x > -tolerance]
    if abs(right[0]) > tolerance:
        raise ValueError("make_grid put no grid line at x = 0; is the section symmetric?")
    right = np.concatenate([[0.0], right[1:]])
    return Grid(np.concatenate([-right[:0:-1], right]), grid.y)


def extrude(section, cells_z, *, finest, f_max, symmetry="none", dz=DZ, pml_cells=10, growth=1.2):
    """FDTD model of the section along z, cells_z cells long, with absorbing layers at both ends.

    finest is the smallest cell across the line (make_grid); it also sets the time step. f_max is
    the highest frequency of interest, for two checks that raise ValueError:

    - no cell may be longer than 1 / CELLS_PER_WAVELENGTH of the wavelength in its material;
    - if the section has more than one dielectric, f_max must stay below BOX_MODE_MARGIN times
      box_cutoff(section), so that box modes cannot travel along the line. A section filled with
      one dielectric is exempt: its line mode has exactly the static pattern, which excites no
      other mode on a uniform line.
    """
    if symmetry not in SYMMETRY_WALLS:
        raise ValueError(f"symmetry must be among {tuple(SYMMETRY_WALLS)}")
    if section.bottom != "ground":
        raise ValueError("V is measured from a ground plane at the bottom of the box")
    _check_symmetric(section)

    full_grid = mirrored_grid(section, finest, growth)
    first_column = 0 if symmetry == "none" else len(full_grid.x) // 2
    plane = SYMMETRY_WALLS[symmetry]
    side = SIDE_WALLS[section.sides]
    boundaries = (
        (plane or side, side),
        (SIDE_WALLS[section.bottom], SIDE_WALLS[section.top]),
        ("cpml", "cpml"),
    )
    z = np.arange(cells_z + 1) * dz
    x = full_grid.x[first_column:]
    model = FdtdModel(x, full_grid.y, z, boundaries=boundaries, pml_cells=pml_cells)

    everywhere = (-np.inf, np.inf)
    for layer in section.layers:
        model.add_dielectric(everywhere, (layer.y0, layer.y1), everywhere, layer.eps_r)
    for signal in section.signals:
        if symmetry != "none" and signal.x1 < 0:
            continue  # the mirror image of a trace in the model
        if plane == "pec" and signal.x0 < 0:
            raise ValueError(f"{signal} crosses the electric wall of the odd mode at x = 0")
        model.add_conductor((signal.x0, signal.x1), (signal.y0, signal.y1), (z[0], z[-1]))

    line_model = LineModel(section, model, full_grid, symmetry, first_column, f_max)
    _check_box_modes(line_model)
    _check_cell_size(line_model)
    return line_model


def _check_symmetric(section):
    box = section.box
    tolerance = 1e-9 * (box.x1 - box.x0)
    original = sorted((s.x0, s.x1, s.y0, s.y1) for s in section.signals)
    mirrored = sorted((-s.x1, -s.x0, s.y0, s.y1) for s in section.signals)
    same = np.allclose(original, mirrored, rtol=0, atol=tolerance)
    if abs(box.x0 + box.x1) > tolerance or not same:
        raise ValueError("the section has to be symmetric about x = 0")


def box_cutoff(section):
    """Estimated lowest cutoff frequency of the modes of the box, other than the line's own.

    The box is taken as filled with eps_series = H / sum(h_i / eps_i), the permittivity that a
    field across the layers sees. A mode that varies across the width W of the box between two
    walls of the same kind is cut off below c / (2 W sqrt(eps)), one that varies up the height H
    below c / (2 H sqrt(eps)), or c / (4 H sqrt(eps)) with an electric wall at one end and a
    magnetic wall at the other. The lowest of these is returned. W is the full width also for a
    half model, whose modes are some of those of the full box.

    The estimate errs high. Across the width it is the Rayleigh quotient of the trial field
    Hz = sin(pi x / W), the same at every height, and the true lowest cutoff is never above that.
    BOX_MODE_MARGIN has to cover this too.

    With a ground plane at the top and the bottom and magnetic walls at the sides, the two planes
    carry a mode of their own, without a cutoff, so the result is 0.
    """
    box = section.box
    width, height = box.x1 - box.x0, box.y1 - box.y0
    # The part of each layer inside the box; a layer outside it counts zero.
    thickness = [
        max(0.0, min(layer.y1, box.y1) - max(layer.y0, box.y0)) for layer in section.layers
    ]
    in_dielectric = sum(h / layer.eps_r for h, layer in zip(thickness, section.layers, strict=True))
    eps_series = height / (height - sum(thickness) + in_dielectric)

    if section.top == section.bottom == "ground" and section.sides == "open":
        return 0.0
    across = C0 / (2 * width * np.sqrt(eps_series))
    quarter_or_half = 2 if section.top == section.bottom else 4
    up = C0 / (quarter_or_half * height * np.sqrt(eps_series))
    return min(across, up)


def _check_box_modes(line_model):
    eps_r = line_model.model.eps_r[:, :, 0]
    if np.all(eps_r == eps_r[0, 0]):
        return
    cutoff = box_cutoff(line_model.section)
    if line_model.f_max > BOX_MODE_MARGIN * cutoff:
        raise ValueError(
            f"f_max {line_model.f_max:.4g} Hz is above {BOX_MODE_MARGIN} times the estimated "
            f"cutoff {cutoff:.4g} Hz of the box modes; make the box smaller"
        )


def _check_cell_size(line_model):
    model = line_model.model
    dx, dy = model.widths[0][:, None], model.widths[1][None, :]
    longest = np.maximum(np.maximum(dx, dy), model.widths[2].max())
    wavelength = C0 / (line_model.f_max * np.sqrt(model.eps_r[:, :, 0]))
    if np.any(longest > wavelength / CELLS_PER_WAVELENGTH):
        worst = np.max(longest / wavelength)
        raise ValueError(
            f"a cell is {worst:.3g} wavelengths long at f_max, more than "
            f"1/{CELLS_PER_WAVELENGTH}; use a smaller box or smaller cells"
        )


def trace_nodes(line_model, trace=0):
    """The grid lines of the model on which trace number `trace` of the section lies.

    Raises ValueError for a trace that a half model holds only as a mirror image.
    """
    signal = line_model.section.signals[trace]
    x, y = line_model.model.lines[:2]
    # The same tolerance as laplace._label_conductors, for edges that make_grid merged.
    tolerance = 1e-4 * min(np.diff(x).min(), np.diff(y).min())
    across = np.flatnonzero((x >= signal.x0 - tolerance) & (x <= signal.x1 + tolerance))
    up = np.flatnonzero((y >= signal.y0 - tolerance) & (y <= signal.y1 + tolerance))
    if len(across) == 0:
        raise ValueError(f"trace {trace} is not in this half model, only its mirror image")
    if up[0] == 0:
        raise ValueError(f"trace {trace} lies on the ground plane")
    center = np.argmin(abs(x - (signal.x0 + signal.x1) / 2))
    if abs(x[center] - (signal.x0 + signal.x1) / 2) > tolerance:
        raise ValueError(f"no grid line runs through the middle of trace {trace}")
    mirrored = signal.x0 < x[0] - tolerance
    return TraceNodes(across[0], across[-1], up[0], up[-1], center, mirrored)


def add_voltage_probe(line_model, name, k, trace=0):
    """Probe of V of a trace at the plane z_k: minus the integral of Ey from y = 0 to the trace.

    The path runs up the middle of the trace. Its record is V at the times (n + 1) dt.
    """
    nodes = trace_nodes(line_model, trace)
    dy = line_model.model.widths[1][: nodes.j0]
    line_model.model.add_probe(name, "Ey", (nodes.center, slice(0, nodes.j0), k), weights=-dy)


def add_current_probe(line_model, name, k, trace=0):
    """Probes of the current of a trace toward +z at z_(k + 1/2), in A, as name:hx and name:hy.

    The loop of hx and hy with index k runs around the trace half a cell outside of it, at
    z_(k + 1/2): hx below and above the trace, hy to its right and left. It is passed
    counterclockwise, seen from +z. Each value is weighted by the length of the loop it stands for,
    the distance between the midpoints of the cells beside it, which is a half cell at a wall. The
    sum is the integral of h around the trace, which the solver's own curl equals to the sum of
    (curl h)_z times the area over the Ez edges inside the loop. Dividing by eta0 turns h into H
    and gives the current.

    A trace that runs into the magnetic wall at x = 0 has half its loop in the model. hy is zero on
    the wall, so the left side drops out and the result is doubled.

    current_record adds the two records. They are I at the times (n + 1/2) dt.
    """
    nodes = trace_nodes(line_model, trace)
    dual_x, dual_y = (spacing[1] for spacing in line_model.model.spacings()[:2])
    factor = (2 if nodes.mirrored else 1) / ETA0
    across = slice(nodes.i0, nodes.i1 + 1)
    up = slice(nodes.j0, nodes.j1 + 1)

    below_and_above = dual_x[across, None] * np.array([1.0, -1.0])
    index = (across, [nodes.j0 - 1, nodes.j1], k)
    line_model.model.add_probe(name + HX, "Hx", index, weights=factor * below_and_above)

    columns, signs = [nodes.i0 - 1, nodes.i1], np.array([-1.0, 1.0])
    if nodes.mirrored:
        columns, signs = [nodes.i1], np.array([1.0])
    left_and_right = signs[:, None] * dual_y[None, up]
    index = (columns, up, k)
    line_model.model.add_probe(name + HY, "Hy", index, weights=factor * left_and_right)


def current_record(solver, name):
    """The current recorded by add_current_probe(..., name, ...)."""
    return solver.probe(name + HX) + solver.probe(name + HY)


def static_field(line_model, voltages, dielectric=False):
    """Ex and Ey across the line, from the Laplace potential with these voltages on the traces.

    The potential is solved on the full grid; a half model takes its part at x >= 0. The arrays are
    indexed [i, j] like the solver's: ex[i, j] lies at (i + 1/2, j), ey[i, j] at (i, j + 1/2), and
    the last entry along the field is zero.
    """
    solver = LaplaceSolver(line_model.section, line_model.full_grid, dielectric)
    phi = solver.potential(voltages)[line_model.first_column :]
    x, y = line_model.model.lines[:2]
    ex, ey = np.zeros(phi.shape), np.zeros(phi.shape)
    ex[:-1, :] = -np.diff(phi, axis=0) / np.diff(x)[:, None]
    ey[:, :-1] = -np.diff(phi, axis=1) / np.diff(y)[None, :]
    return ex, ey
