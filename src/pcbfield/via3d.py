"""A through via from the microstrip on the top of the board to the one on the bottom (Phase 4).

The model of the via (design log, D-032) is built from a stackup whose outer layers mirror each
other, such as the example board: a signal layer on the top and the bottom, each with a plane
across the dielectric next to it.

- The top trace runs along z from the -z absorbing layer to the via axis at z = 0, the bottom trace
  from the axis to the +z layer. The via is a square barrel through the whole board, with square
  pads on the top and the bottom layer. Every plane has a square hole, the antipad, around it. The
  inner signal layers hold no copper.
- With return vias, two more vias like the signal via stand at x = +-RETURN_X, z = 0. They pass
  through the planes without a hole, so they connect them.
- The model is the half at x >= 0, with a magnetic wall at x = 0: the via and its traces are
  symmetric about it, and a wave from one trace stays even. At the other end of x is an absorbing
  layer, which the planes run through, so the plane pairs are infinite: the wave that the via
  launches between them leaves the model. The ends of z are absorbing layers too, which the planes,
  dielectrics and traces run through. All absorbing layers have alpha 0 (B-014).
- Magnetic walls lie air_heights h above the top copper and below the bottom copper, h the height
  of the dielectric under a trace. Between a plane and such a wall no wave travels below a cutoff
  far above the band, so the line regions have no slowly ringing box modes.

The grid has a line on every edge of the copper, with the finest cells next to the edges. Across
the board, x and y, the cells grow up to LARGEST_CELL; the absorbing layer on x has cells of that
size. Along z the cells are graded within Z_CORE of the via axis and DZ long beyond, where the
ports lie. The inner copper layers are one cell thick on every grid. The y lines from the top
reference plane up are mirrored to the bottom, so the two lines are mirror images of each other on
the grid, exactly.

Each trace is a line3d.LineModel in its region of the model (line_region), for its mode source and
its ports: the top one above its plane, the bottom one upside down below its plane.
"""

from dataclasses import dataclass, replace

import numpy as np

from pcbfield import line3d
from pcbfield.cross_section import Rect
from pcbfield.fdtd_model import C0, FdtdModel
from pcbfield.grid import graded_lines
from pcbfield.stackup import Copper, Dielectric, line_section

MM = 1e-3
EVERYWHERE = (-np.inf, np.inf)
# Sizes of the via, assumed (design log, D-032); a board maker's sizes may differ.
BARREL = 0.25 * MM  # side of the square barrel
PAD = 0.50 * MM  # side of the square pads on the top and the bottom layer
ANTIPAD = 0.80 * MM  # side of the square holes in the planes around the signal via
RETURN_X = 1.0 * MM  # x of the two return vias, at z = 0
# The model's size.
AIR_HEIGHTS = 10  # magnetic walls this many h beyond the outer copper
X_CORE = 2.5 * MM  # x from the wall at x = 0 to the absorbing layer
Z_CORE = 1.0 * MM  # z within which the cells are graded around the via axis
PML_CELLS = 10
# Cells grow up to this across the board: a fifth of the 0.75 mm that the check of the cell size
# allows in air at 20 GHz, and less than half of the 0.37 mm in eps_r 4.2.
LARGEST_CELL = 0.15 * MM
F_MAX = 20e9  # Hz
CELLS_PER_WAVELENGTH = line3d.CELLS_PER_WAVELENGTH


@dataclass(frozen=True)
class BoardLayer:
    """A layer of the stackup at its height in the model: y = 0 is the middle of the board."""

    layer: Copper | Dielectric
    y0: float  # m, bottom
    y1: float  # m, top


@dataclass(frozen=True)
class ViaModel:
    model: FdtdModel
    top: line3d.LineModel  # the trace on the top layer, its plane below it
    bottom: line3d.LineModel  # the trace on the bottom layer, its plane above it
    layers: tuple[BoardLayer, ...]  # top to bottom
    return_vias: bool
    axis: int  # k of the via axis, z = 0


@dataclass(frozen=True)
class RunSize:
    cells: int
    dt: float  # s
    echo_steps: int  # the shortest run of a port (line_cases.echo_steps)


def board_layers(stackup):
    """The layers of the stackup, top to bottom, at their heights, the middle of the board at 0."""
    top = sum(layer.thickness for layer in stackup.layers) / 2
    result = []
    for layer in stackup.layers:
        result.append(BoardLayer(layer, top - layer.thickness, top))
        top -= layer.thickness
    return tuple(result)


def via_model(
    stackup,
    line_name,
    *,
    finest,
    return_vias,
    line_cells,
    growth=1.2,
    air_heights=AIR_HEIGHTS,
    x_core=X_CORE,
    f_max=F_MAX,
):
    """The via between the trace `line_name` on the top layer and its mirror image on the bottom.

    finest and growth grade the grid around the edges of the copper. line_cells is the number of
    cells of DZ on each side of the graded part, the absorbing layer included; the ports go there.
    Both cases, with and without return vias, have the same grid, so they differ only in copper.
    Raises ValueError if the outer layers do not mirror each other, the line is not on the top
    layer, or a cell is longer than 1 / CELLS_PER_WAVELENGTH of a wavelength at f_max.
    """
    layers = board_layers(stackup)
    _check_outer_layers(layers)
    line = stackup.line(line_name)
    if line.layer != layers[0].layer.name or line.spacing is not None:
        raise ValueError(f"{line_name} must be a single trace on the top layer")
    if line_cells <= PML_CELLS:
        raise ValueError(f"line_cells must be more than the {PML_CELLS} absorbing cells")
    height = layers[1].layer.thickness  # of the dielectric under the trace
    top_wall = layers[0].y1 + air_heights * height

    x = _x_lines(line.width, x_core, finest, growth)
    y = _y_lines(layers, top_wall, finest, growth)
    z = _z_lines(finest, growth, line_cells)
    model = FdtdModel(
        x,
        y,
        z,
        boundaries=(("pmc", "cpml"), ("pmc", "pmc"), ("cpml", "cpml")),
        pml_cells=PML_CELLS,
        cpml_alpha=line3d.LINE_CPML_ALPHA,
    )
    for index, board_layer in enumerate(layers):
        eps_r = _permittivity(layers, index)
        if eps_r != 1.0:
            model.add_dielectric(EVERYWHERE, (board_layer.y0, board_layer.y1), EVERYWHERE, eps_r)
    _add_copper(model, layers, line.width, return_vias)
    _check_cell_size(model, f_max)

    # The section of the top trace, upright, across the whole width of the model.
    section = line_section(stackup, line_name, margin=air_heights, walls="open")
    box = section.box
    section = replace(section, box=Rect(-x[-1], x[-1], box.y0, box.y1))
    plane = layers[2]  # the plane under the top trace; its mirror image is above the bottom one
    top = line3d.line_region(
        section, model, plane_row=_row(y, plane.y1), plane="below", symmetry="even", f_max=f_max
    )
    bottom = line3d.line_region(
        section, model, plane_row=_row(y, -plane.y1), plane="above", symmetry="even", f_max=f_max
    )
    return ViaModel(model, top, bottom, layers, return_vias, _row(z, 0.0))


def run_size(via):
    """Cells, time step and echo_steps of a via model, before any source is added.

    echo_steps is line_cases.echo_steps of the model with a mode source: the time for a wave to run
    twice its length at c / sqrt(largest eps_r), plus the pulse. From these and the rate of one
    measured run, the time of a run on another grid can be projected (design log, D-032).
    """
    model = via.model
    length = model.lines[2][-1] - model.lines[2][0]
    speed = C0 / np.sqrt(model.eps_r.max())
    echo = int(np.ceil(2 * length / speed / model.dt)) + line3d.pulse_steps(model.dt)
    return RunSize(int(np.prod(model.cells)), model.dt, echo)


# ---- the parts of the model ----------------------------------------------------------------------


def _kind(layer):
    """What a layer is, without its name: for comparing a layer with its mirror image."""
    if isinstance(layer, Copper):
        return ("copper", layer.thickness, layer.role, layer.fill)
    return ("dielectric", layer.thickness, layer.material)


def _is_copper(layer, role):
    return isinstance(layer, Copper) and layer.role == role


def _check_outer_layers(layers):
    """A signal layer on the top, a plane across the dielectric under it, and the same mirrored."""
    top = [board_layer.layer for board_layer in layers[:3]]
    bottom = [board_layer.layer for board_layer in layers[:-4:-1]]
    if len(layers) < 7 or [_kind(layer) for layer in top] != [_kind(layer) for layer in bottom]:
        raise ValueError("the three outer layers on the bottom must mirror those on the top")
    if not (_is_copper(top[0], "signal") and _is_copper(top[2], "plane")):
        raise ValueError("the top layer must be a signal layer, with a plane under its dielectric")


def _permittivity(layers, index):
    """eps_r of a layer: its material, the fill of a signal layer, or in a plane's holes that of
    the dielectrics next to it, which must be the same."""
    layer = layers[index].layer
    if isinstance(layer, Dielectric):
        return layer.material.eps_r
    if layer.role == "signal":
        return layer.fill.eps_r
    neighbours = {layers[index - 1].layer.material.eps_r, layers[index + 1].layer.material.eps_r}
    if len(neighbours) != 1:
        raise ValueError(f"plane {layer.name} lies between two dielectrics; its holes need one")
    return neighbours.pop()


def _x_lines(trace_width, x_core, finest, growth):
    """Lines from the wall at x = 0 to x_core, then PML_CELLS cells of LARGEST_CELL."""
    edges = {trace_width / 2, BARREL / 2, PAD / 2, ANTIPAD / 2}
    edges |= {RETURN_X + side * size / 2 for side in (-1, 1) for size in (BARREL, PAD)}
    core = graded_lines(edges, 0.0, x_core, finest, growth, LARGEST_CELL)
    core[0], core[-1] = 0.0, x_core  # exactly, not up to rounding: line_region needs x = 0
    return np.concatenate([core, x_core + LARGEST_CELL * np.arange(1, PML_CELLS + 1)])


def _y_lines(layers, top_wall, finest, growth):
    """Lines on every surface of a layer, one cell through each inner copper layer, mirrored.

    An inner copper layer is a plane, or a signal layer without copper in this model, filled like
    the dielectrics next to it. Two cells through its 35 um would be the smallest cells of the grid
    and shorten the time step. The lines from the bottom surface of the top line's plane up to the
    top wall are mirrored to the bottom, so the two outer regions are mirror images to the last bit.
    """
    edges = {y for board_layer in layers for y in (board_layer.y0, board_layer.y1)}
    lines = graded_lines(edges, -top_wall, top_wall, finest, growth, LARGEST_CELL)
    lines[-1] = top_wall
    tolerance = 1e-6 * finest
    for board_layer in layers[1:-1]:
        if isinstance(board_layer.layer, Copper):
            inside = (lines > board_layer.y0 + tolerance) & (lines < board_layer.y1 - tolerance)
            lines = lines[~inside]
    split = layers[2].y0
    top = lines[lines >= split - tolerance]
    middle = lines[(lines > -split + tolerance) & (lines < split - tolerance)]
    return np.concatenate([-top[::-1], middle, top])


def _z_lines(finest, growth, line_cells):
    """Lines graded within Z_CORE of the via axis, mirrored about it, then line_cells of DZ."""
    edges = {side * size / 2 for side in (-1, 1) for size in (BARREL, PAD, ANTIPAD)} | {0.0}
    lines = graded_lines(edges, -Z_CORE, Z_CORE, finest, growth, line3d.DZ)
    half = lines[lines > 1e-6 * finest]
    half[-1] = Z_CORE
    half = np.concatenate([half, Z_CORE + line3d.DZ * np.arange(1, line_cells + 1)])
    return np.concatenate([-half[::-1], [0.0], half])


def _add_copper(model, layers, trace_width, return_vias):
    """The traces, the vias with their pads, and the planes with their holes."""
    top, bottom = layers[0], layers[-1]
    trace = (-trace_width / 2, trace_width / 2)
    model.add_conductor(trace, (top.y0, top.y1), (-np.inf, 0.0))
    model.add_conductor(trace, (bottom.y0, bottom.y1), (0.0, np.inf))

    centers = (0.0, RETURN_X) if return_vias else (0.0,)
    for x in centers:
        barrel = ((x - BARREL / 2, x + BARREL / 2), (-BARREL / 2, BARREL / 2))
        model.add_conductor(barrel[0], (bottom.y0, top.y1), barrel[1])
        pad = ((x - PAD / 2, x + PAD / 2), (-PAD / 2, PAD / 2))
        for outer in (top, bottom):
            model.add_conductor(pad[0], (outer.y0, outer.y1), pad[1])

    # A plane with a square hole around the signal via, as three boxes: beyond the hole in x, and
    # before and after it in z. The return vias pass through the plane without a hole.
    half = ANTIPAD / 2
    for board_layer in layers:
        if _is_copper(board_layer.layer, "plane"):
            y = (board_layer.y0, board_layer.y1)
            model.add_conductor((half, np.inf), y, EVERYWHERE)
            model.add_conductor((-np.inf, half), y, (-np.inf, -half))
            model.add_conductor((-np.inf, half), y, (half, np.inf))


def _row(lines, value):
    """The index of the grid line at `value`; ValueError if there is none."""
    index = int(np.argmin(abs(lines - value)))
    if abs(lines[index] - value) > 1e-6 * np.diff(lines).min():
        raise ValueError(f"no grid line at {value}")
    return index


def _check_cell_size(model, f_max):
    """No cell longer than 1 / CELLS_PER_WAVELENGTH of the wavelength in its material at f_max."""
    dx, dy, dz = model.widths
    longest = np.maximum(np.maximum(dx[:, None, None], dy[None, :, None]), dz[None, None, :])
    wavelength = C0 / (f_max * np.sqrt(model.eps_r))
    worst = np.max(longest / wavelength)
    if worst > 1 / CELLS_PER_WAVELENGTH:
        raise ValueError(
            f"a cell is {worst:.3g} wavelengths long at f_max, more than "
            f"1/{CELLS_PER_WAVELENGTH}; use smaller cells"
        )
