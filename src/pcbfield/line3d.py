"""Lines along z for Phase 3: a cross-section extruded into an FDTD model, and probes of V and I.

The cross-section from Phase 1 lies in x and y, and the line runs along z (design log, D-015):

- Across the line the box is closed, as in Phase 1: a "ground" side is an electric wall ("pec") and
  an "open" side a magnetic wall ("pmc"). Only the two ends of z have absorbing layers, without
  alpha (B-014), which the traces and the dielectrics run through to the wall behind them.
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

A line can also be one of several in a larger model, such as a microstrip on the top or the bottom
of a board (Phase 4). Its cross-section then fills a region of the model's rows: from the surface
of its reference plane up to the far side of its box, or down to it for a line under its plane,
which the model holds upside down (line_region). The model's plane, a conductor across the whole
width, separates the region from the rest of the cross-section, so the region's own Laplace
solution is the static field of the whole cross-section.
"""

from dataclasses import dataclass

import numpy as np

from pcbfield.cross_section import CrossSection
from pcbfield.fdtd_model import C0, ETA0, FdtdModel
from pcbfield.grid import Grid, make_grid
from pcbfield.laplace import LaplaceSolver
from pcbfield.signals import gaussian_pulse, probe_offset, spectrum

MM = 1e-3
DZ = 0.1 * MM  # length of the cells along the line

# Wall at x = 0 of a half model, and the walls for the kinds of sides of a CrossSection.
SYMMETRY_WALLS = {"none": None, "even": "pmc", "odd": "pec"}
SIDE_WALLS = {"ground": "pec", "open": "pmc"}

# No cell may be longer than a wavelength at the highest frequency divided by this, in its material.
CELLS_PER_WAVELENGTH = 20
# The highest frequency may be at most this fraction of the estimated cutoff of the box modes.
BOX_MODE_MARGIN = 0.8
# Alpha of the absorbing layers at the ends of z, times their thickness (fdtd_model.CPML_ALPHA).
# With the 0.03 of Phase 2, field at low frequencies is held in the layer and leaks back onto the
# line long after the pulse, which makes the result depend on where the run stops (design log,
# B-014). Alpha was chosen for the near field of a point source (D-011); a mode source
# launches the line's own mode instead.
LINE_CPML_ALPHA = 0.0

# Suffixes of the two probes whose sum is the current of a trace.
HX, HY = ":hx", ":hy"


@dataclass(frozen=True)
class LineModel:
    """A line along z in a model, with the full mirrored grid of its cross-section.

    The section is upright, with its reference plane at the bottom of its box, and full_grid is in
    its coordinates. Row j of full_grid.y is row plane_row + j of the model for a plane below the
    trace, and row plane_row - j for a plane above it (model_rows). A model made by extrude is the
    section alone: plane_row 0 and the plane below.
    """

    section: CrossSection  # both halves, symmetric about x = 0
    model: FdtdModel
    full_grid: Grid  # across the whole section, mirror symmetric about x = 0
    symmetry: str  # "none" for the full section, "even" or "odd" for the half at x >= 0
    first_column: int  # index in full_grid.x of the model's first grid line
    f_max: float  # Hz, highest frequency the model is meant for
    growth: float | None  # of make_grid, so that a longer model of the section gets the same grid
    plane_row: int = 0  # the model's row of the surface of the reference plane
    # The plane lies "below" the trace, or "above" it: then the model holds the section upside down.
    plane: str = "below"

    @property
    def grid(self):
        """The grid of the model across z, a part of full_grid for a half model made by extrude."""
        return Grid(self.model.lines[0], self.model.lines[1])

    def model_rows(self):
        """The model's row of each line of full_grid.y."""
        step = 1 if self.plane == "below" else -1
        return self.plane_row + step * np.arange(len(self.full_grid.y))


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

    finest is the smallest cell across the line and growth the factor by which the cells grow away
    from the edges (make_grid); finest also sets the time step. f_max is the highest frequency of
    interest, for two checks that raise ValueError:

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
    model = FdtdModel(
        x, full_grid.y, z, boundaries=boundaries, pml_cells=pml_cells, cpml_alpha=LINE_CPML_ALPHA
    )

    everywhere = (-np.inf, np.inf)
    for layer in section.layers:
        model.add_dielectric(everywhere, (layer.y0, layer.y1), everywhere, layer.eps_r)
    for signal in section.signals:
        if symmetry != "none" and signal.x1 < 0:
            continue  # the mirror image of a trace in the model
        if plane == "pec" and signal.x0 < 0:
            raise ValueError(f"{signal} crosses the electric wall of the odd mode at x = 0")
        model.add_conductor((signal.x0, signal.x1), (signal.y0, signal.y1), (z[0], z[-1]))

    line_model = LineModel(section, model, full_grid, symmetry, first_column, f_max, growth)
    _check_box_modes(line_model)
    _check_cell_size(line_model)
    return line_model


PLANE_SIDES = ("below", "above")


def line_region(section, model, *, plane_row, plane="below", symmetry="even", f_max):
    """The line of `section` in a model built elsewhere, such as one line of a board (Phase 4).

    The section is given upright, with its reference plane at the bottom of its box, in its own
    coordinates. In the model it fills the rows from plane_row, the surface of the plane, up to the
    far side of the box (plane "below"), or down to it (plane "above": the model holds the section
    upside down, like a microstrip on the bottom of a board). The caller builds the model: its
    conductors and dielectrics in these rows must be those of the section, and the plane must be
    a conductor across the whole width, so that nothing outside the region reaches the line. Its
    rows must have the heights of the section's grid lines, and a model row must lie on the far
    side of the box.

    The full grid of the section is made from the model's lines: x mirrored for a half model,
    whose wall at x = 0 must be that of the symmetry, and y the heights of the region's rows above
    or below the plane, counted from the bottom of the box. So Laplace is solved on the model's
    own lines.
    """
    if plane not in PLANE_SIDES:
        raise ValueError(f"plane must be among {PLANE_SIDES}")
    if symmetry not in SYMMETRY_WALLS:
        raise ValueError(f"symmetry must be among {tuple(SYMMETRY_WALLS)}")
    if section.bottom != "ground":
        raise ValueError("give the section upright, with its ground plane at the bottom of the box")
    _check_symmetric(section)
    x, y = model.lines[:2]
    # A negative row would count from the top of the model in the slices below.
    if not 0 <= plane_row < len(y):
        raise ValueError(f"plane_row must be a row of the model, 0 to {len(y) - 1}")
    tolerance = 1e-6 * min(model.widths[0].min(), model.widths[1].min())

    if symmetry == "none":
        full_x, first_column = x, 0
    else:
        if x[0] != 0.0 or model.boundaries[0][0] != SYMMETRY_WALLS[symmetry]:
            raise ValueError(
                f"the {symmetry} half model needs a {SYMMETRY_WALLS[symmetry]} at x = 0"
            )
        full_x, first_column = np.concatenate([-x[:0:-1], x]), len(x) - 1
    box = section.box
    if abs(full_x[0] - box.x0) > tolerance or abs(full_x[-1] - box.x1) > tolerance:
        raise ValueError("the section's box must span the model's width")

    # Heights above (or below) the plane of the model's rows, out to the far side of the box.
    beyond = y[plane_row:] if plane == "below" else y[plane_row::-1]
    heights = abs(beyond - y[plane_row])
    count = np.count_nonzero(heights <= box.y1 - box.y0 + tolerance)
    if abs(heights[count - 1] - (box.y1 - box.y0)) > tolerance:
        raise ValueError("no row of the model lies on the far side of the section's box")
    full_grid = Grid(full_x, box.y0 + heights[:count])
    return LineModel(
        section, model, full_grid, symmetry, first_column, f_max, None, plane_row, plane
    )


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

    Raises ValueError for a trace that a half model holds only as a mirror image. The rows are
    found in the section's own grid and then turned into the model's rows, so j0 < j1 also for a
    line upside down.
    """
    signal = line_model.section.signals[trace]
    x, y = line_model.model.lines[0], line_model.full_grid.y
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
    rows = line_model.model_rows()[up]
    return TraceNodes(across[0], across[-1], rows.min(), rows.max(), center, mirrored)


def add_voltage_probe(line_model, name, k, trace=0):
    """Probe of V of a trace at the plane z_k: the trace's potential minus that of its plane.

    The path runs along the middle of the trace, from the plane to the trace. Its record is V at
    the times (n + 1) dt. V = -(integral of E along the path): for a plane below, the path runs
    toward +y and the weights are -dy; for a plane above it runs toward -y, from the plane down to
    the top of the trace, and the weights are +dy.
    """
    nodes = trace_nodes(line_model, trace)
    dy = line_model.model.widths[1]
    plane = line_model.plane_row
    if line_model.plane == "below":
        edges, weights = slice(plane, nodes.j0), -dy[plane : nodes.j0]
    else:
        edges, weights = slice(nodes.j1, plane), dy[nodes.j1 : plane]
    line_model.model.add_probe(name, "Ey", (nodes.center, edges, k), weights=weights)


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

    The potential is solved on the full grid; a half model takes its part at x >= 0. It is put into
    the model's rows of the line (model_rows), upside down for a plane above, and the differences
    are taken there. So for a plane above, Ey is the upright section's, mirrored and negated.
    Outside the line's rows the field is zero. The arrays are indexed [i, j] like the solver's
    across z: ex[i, j] lies at (i + 1/2, j), ey[i, j] at (i, j + 1/2), and the last entry along the
    field is zero.
    """
    solver = LaplaceSolver(line_model.section, line_model.full_grid, dielectric)
    model = line_model.model
    rows = line_model.model_rows()
    low, high = rows.min(), rows.max()
    phi = np.zeros(model.shape[:2])
    phi[:, rows] = solver.potential(voltages)[line_model.first_column :]
    x, y = model.lines[:2]
    ex, ey = np.zeros(phi.shape), np.zeros(phi.shape)
    region = slice(low, high + 1)
    ex[:-1, region] = -np.diff(phi[:, region], axis=0) / np.diff(x)[:, None]
    ey[:, low:high] = -np.diff(phi[:, region], axis=1) / np.diff(y)[None, low:high]
    return ex, ey


# ---- excitation, runs and ports ------------------------------------------------------------------

SOURCE_BANDWIDTH = 30e9  # Hz, of the pulse of a mode source (signals.gaussian_pulse)


def pulse_steps(dt, bandwidth=SOURCE_BANDWIDTH):
    """Time steps of the pulse of add_mode_source: 9 widths of gaussian_pulse, plus one.

    The pulse peaks 4.5 widths after its start, so it ends as small as it starts.
    """
    width = 0.58 / bandwidth  # that of gaussian_pulse
    return int(np.ceil(9 * width / dt)) + 1


def mode_voltages(line_model):
    """Voltages of the traces in the mode that a model holds.

    (1,) for one trace, (1, 1) for the even and (1, -1) for the odd mode of a pair. A full model of
    a pair can carry either mode, so it has no default.
    """
    count = len(line_model.section.signals)
    if count == 1:
        return (1.0,)
    if count == 2 and line_model.symmetry == "even":
        return (1.0, 1.0)
    if count == 2 and line_model.symmetry == "odd":
        return (1.0, -1.0)
    raise ValueError("give the voltages of the traces: the model can hold more than one mode")


def add_mode_source(line_model, k, *, voltages=None, weights="current", bandwidth=SOURCE_BANDWIDTH):
    """Soft source at the plane z_k: the pattern of the line's mode, times a pulse.

    In every time step the pulse times a weight is added to each Ex and Ey across the line that is
    not a conductor. Adding w to E is what an impressed current J = -w / (eta0 cb) does in the
    update E = ca E + cb (curl h - eta0 J). By reciprocity, a current J excites each mode of the
    line in proportion to the integral of J times that mode's E. In the static limit, only J
    proportional to the static field of the line without dielectrics, E_air, is orthogonal to all
    other modes; on a line filled with one dielectric this holds at every frequency. So the
    weights are (design log, D-016)

        weights="current":  w = E_air cb / (c dt),  which is E_air / eps_r of the edge without loss,
        weights="field":    w = E of the static field with the dielectrics,

    with E from static_field and the trace voltages of mode_voltages unless given. In a line
    filled with one dielectric both are the same pattern, an exact mode of the grid. On a
    microstrip "field" leaves a much larger near field than "current" (design log, D-017).

    The pulse is signals.gaussian_pulse with the given bandwidth, which has no DC part, so the
    source leaves no charge behind. It is cut after 9 widths, where it is as small as at its start.
    """
    model = line_model.model
    if not model.pml_cells[2] <= k < model.cells[2] - model.pml_cells[2]:
        raise ValueError(f"plane {k} of the source lies in an absorbing layer")
    if voltages is None:
        voltages = mode_voltages(line_model)
    if weights == "current":
        fields = static_field(line_model, voltages, dielectric=False)
    elif weights == "field":
        fields = static_field(line_model, voltages, dielectric=True)
    else:
        raise ValueError('weights must be "current" or "field"')

    pulse = gaussian_pulse(model.dt, pulse_steps(model.dt, bandwidth), bandwidth)
    coefficients = model.e_coefficients()
    for name, field in zip(("Ex", "Ey"), fields, strict=True):
        cb = coefficients[name][1][:, :, k]
        w = field * cb / (C0 * model.dt) if weights == "current" else np.where(cb > 0, field, 0.0)
        i, j = np.nonzero(w)
        model.add_source(name, (i, j, k), pulse, weights=w[i, j])


class NotQuiet(RuntimeError):
    """The probes were not quiet at the cap on steps.

    A class of its own, because a CUDA call that fails raises a RuntimeError as well.
    """


def run_until_quiet(solver, line_model, *, cap, chunk=2000, quiet=1e-6, min_steps=0):
    """Run the solver in chunks until all probes have died out; return the number of steps.

    A probe is quiet when its largest magnitude in the last chunk is at most `quiet` times its
    largest magnitude so far. The run stops after a chunk in which every probe is quiet, the
    sources have ended and at least min_steps have run. A probe that has recorded only zeros is not
    quiet: its wave has not arrived yet. A probe that is quiet between two waves is quiet, so a
    caller that expects a later wave, such as the echo of an absorbing layer, gives min_steps
    (design log, B-018).

    Raises NotQuiet if that has not happened after `cap` steps. A record cut off early is
    wrong at low frequencies without any sign of it (design log, B-011). Running in chunks keeps
    the memory of the compiled solvers small: they store every point of every probe until the end
    of a call to run.
    """
    model = line_model.model
    source_steps = max((len(source.waveform) for source in model.sources), default=0)
    steps = 0
    while steps < cap:
        count = min(chunk, cap - steps)
        solver.run(count)
        steps += count
        if steps >= max(source_steps, min_steps) and all(
            _is_quiet(solver.probe(name), count, quiet) for name in model.probes
        ):
            return steps
    raise NotQuiet(f"the probes were not quiet after {cap} steps")


def _is_quiet(record, last, quiet):
    peak = np.max(np.abs(record))
    return peak > 0 and np.max(np.abs(record[-last:])) <= quiet * peak


@dataclass(frozen=True)
class Port:
    """V and I probes at several planes of a uniform piece of line (transmission.fit_port)."""

    name: str
    planes: tuple[int, ...]  # k of the planes
    voltage_z: np.ndarray  # m, z_k, where V is measured
    current_z: np.ndarray  # m, z_(k + 1/2), where I is measured


def add_port(line_model, name, planes, trace=0):
    """Probes of V and I of a trace at the planes z_k, k in `planes`; returns the Port."""
    model = line_model.model
    planes = tuple(int(k) for k in planes)
    if any(not model.pml_cells[2] <= k < model.cells[2] - model.pml_cells[2] for k in planes):
        raise ValueError("a plane of the port lies in an absorbing layer")
    for p, k in enumerate(planes):
        add_voltage_probe(line_model, f"{name}.V{p}", k, trace)
        add_current_probe(line_model, f"{name}.I{p}", k, trace)
    z = model.lines[2][list(planes)]
    return Port(name, planes, z, z + model.widths[2][list(planes)] / 2)


def port_spectra(solver, line_model, port, frequencies):
    """Spectra of V and I at the planes of a port, rows = planes, columns = frequencies.

    Both belong to the same instants: entry n of a V record is at (n + 1) dt and of an I record at
    (n + 1/2) dt (signals.probe_offset).
    """
    dt = line_model.model.dt
    count = range(len(port.planes))
    voltage = [solver.probe(f"{port.name}.V{p}") for p in count]
    current = [current_record(solver, f"{port.name}.I{p}") for p in count]
    return (
        np.array([spectrum(v, dt, frequencies, probe_offset("Ey")) for v in voltage]),
        np.array([spectrum(i, dt, frequencies, probe_offset("Hx")) for i in current]),
    )


def differential_spectra(solver, line_model, ports, frequencies):
    """Spectra of V1 - V2 and (I1 - I2) / 2 of a pair, from the ports of its two traces.

    ports[0] belongs to the first trace and ports[1] to the second, at the same planes. In the odd
    mode V2 = -V1 and I2 = -I1, so the voltage is 2 V1 at the current I1: their ratio is the
    differential impedance, 2 Z_odd. An even part, the same on both traces, drops out of both.
    """
    first, second = ports
    if first.planes != second.planes:
        raise ValueError("the ports of the two traces must have the same planes")
    v1, i1 = port_spectra(solver, line_model, first, frequencies)
    v2, i2 = port_spectra(solver, line_model, second, frequencies)
    return v1 - v2, (i1 - i2) / 2
