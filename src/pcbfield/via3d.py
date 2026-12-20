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

A run of the via (via_case, design log D-033) has a source on one line and two sets of planes on
each, laid out along z from the via axis outward as

    via axis | near | set N | ... | set F, shift further out | gap | source | 10 | absorbing layer

The sets of planes overlap, so the second costs only probes. Both are referred to the via axis,
z = 0, so S belongs to the via and its first millimetres of line. S comes from two runs, one per
source (line_cases.two_port). The board's lines without the via (board_lines) give the gap
from the source to the planes and check the line regions (test T23).

From S of a via come the power it sends into the plane pairs (plane_pair_power), its delay
(excess_delay), the pi network C/2 - L - C/2 fitted to it (pi_network) and its value at DC
(dc_intercepts, test T27): design log, V-012.
"""

from dataclasses import dataclass, replace

import numpy as np

from pcbfield import line3d, line_cases
from pcbfield.cross_section import Rect
from pcbfield.fdtd_model import C0, FdtdModel
from pcbfield.grid import graded_lines
from pcbfield.stackup import Copper, Dielectric, line_section
from pcbfield.transmission import abcd_to_s, s_to_abcd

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
PLANES = line_cases.PLANES  # of a port
GAP_CELLS = line_cases.GAP_CELLS  # between an absorbing layer and a source
# Cells grow up to this across the board: a fifth of the 0.75 mm that the check of the cell size
# allows in air at 20 GHz, and less than half of the 0.37 mm in eps_r 4.2.
LARGEST_CELL = 0.15 * MM
F_MAX = 20e9  # Hz
CELLS_PER_WAVELENGTH = line3d.CELLS_PER_WAVELENGTH
# The ports of a run (design log, D-033): distances along z from the via axis.
NEAR = 3.0 * MM  # to the plane of set N nearest to the via
SHIFT = 1.5 * MM  # set F lies this much further from the via than set N
PORT_SETS = ("F", "N")  # S of the via comes from set F, further from its near field
# fit_port's lower bound of beta times the plane spacing, so that one set of planes reaches down
# to 0.25 GHz (design log, D-029).
MIN_BETA_SPACING = 0.02
# A run stops when its probes are quiet to this. Ten times below the 1e-3 of tests T24 to T26
# (B-015) would be 1e-4, but without return vias the records then end while a slow tail at low
# frequencies is still arriving: doubling such a record changed S by 8.9e-3 at 0.25 GHz, against
# 2.05e-4 with this (design log, B-019).
QUIET = 1e-6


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
class BoardLines:
    """The two lines of a via model without the via (board_lines_model)."""

    model: FdtdModel
    top: line3d.LineModel
    bottom: line3d.LineModel
    layers: tuple[BoardLayer, ...]


@dataclass(frozen=True)
class ViaLayout:
    """Where a via run puts its planes and its source, in cells of DZ beyond the graded part of z.

    The cells are counted outward from z = +-Z_CORE on each line, the same on both.
    """

    spacing: int  # between the planes of a port
    planes: dict[str, tuple[int, ...]]  # of each set of PORT_SETS, from the via outward
    source: int
    line_cells: int  # of via_model: to the end of the absorbing layer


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

    finest and growth grade the grid around the edges of the copper; finest is one length in m, or
    one each for x, y and z, to refine them apart (design log, B-020). line_cells is the number of
    cells of DZ on each side of the graded part, the absorbing layer included; the ports go there.
    Both cases, with and without return vias, have the same grid, so they differ only in copper.
    Raises ValueError if the outer layers do not mirror each other, the line is not on the top
    layer, or a cell is longer than 1 / CELLS_PER_WAVELENGTH of a wavelength at f_max.
    """
    if line_cells <= PML_CELLS:
        raise ValueError(f"line_cells must be more than the {PML_CELLS} absorbing cells")
    z = _z_lines(_per_axis(finest)[2], growth, line_cells)

    def copper(model, layers, trace_width):
        for box in copper_boxes(layers, trace_width, return_vias):
            model.add_conductor(*box)

    model, top, bottom, layers = _board(
        stackup, line_name, z, copper, finest, growth, air_heights, x_core, f_max
    )
    return ViaModel(model, top, bottom, layers, return_vias, _row(z, 0.0))


def board_lines_model(
    stackup,
    line_name,
    *,
    finest,
    cells_z,
    growth=1.2,
    air_heights=AIR_HEIGHTS,
    x_core=X_CORE,
    f_max=F_MAX,
):
    """The two lines of via_model without the via: each a uniform line in its region (test T23).

    The grid across the board, the layers and the boundaries are those of via_model, but both
    traces and every plane run the whole length of z, cells_z cells of DZ, and there is no via.
    Each line is then closed off from the other by its plane.
    """
    z = line3d.DZ * np.arange(cells_z + 1)

    def copper(model, layers, trace_width):
        for outer in (layers[0], layers[-1]):
            model.add_conductor(
                (-trace_width / 2, trace_width / 2), (outer.y0, outer.y1), EVERYWHERE
            )
        for board_layer in layers:
            if _is_copper(board_layer.layer, "plane"):
                model.add_conductor(EVERYWHERE, (board_layer.y0, board_layer.y1), EVERYWHERE)

    model, top, bottom, layers = _board(
        stackup, line_name, z, copper, finest, growth, air_heights, x_core, f_max
    )
    return BoardLines(model, top, bottom, layers)


def _board(stackup, line_name, z, add_copper, finest, growth, air_heights, x_core, f_max):
    """The model of the board on the z lines given, with its copper from add_copper.

    Returns (model, top, bottom, layers): top and bottom are the line models of the two traces.
    """
    layers = board_layers(stackup)
    _check_outer_layers(layers)
    line = stackup.line(line_name)
    if line.layer != layers[0].layer.name or line.spacing is not None:
        raise ValueError(f"{line_name} must be a single trace on the top layer")
    height = layers[1].layer.thickness  # of the dielectric under the trace
    top_wall = layers[0].y1 + air_heights * height

    finest_x, finest_y, _ = _per_axis(finest)
    x = _x_lines(line.width, x_core, finest_x, growth)
    y = _y_lines(layers, top_wall, finest_y, growth)
    model = FdtdModel(
        x,
        y,
        z,
        boundaries=(("pmc", "cpml"), ("pmc", "pmc"), ("cpml", "cpml")),
        pml_cells=PML_CELLS,
        cpml_alpha=line3d.LINE_CPML_ALPHA,
    )
    for heights, eps_r in dielectric_slabs(layers):
        model.add_dielectric(EVERYWHERE, heights, EVERYWHERE, eps_r)
    add_copper(model, layers, line.width)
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
    return model, top, bottom, layers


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


# ---- runs (design log, D-033) --------------------------------------------------------------------


def port_spacing(stackup, line_name, frequencies, *, finest, min_beta_spacing, **options):
    """Spacing of the planes of a port on the top line of the via model, in cells of DZ.

    line_cases.plane_spacing_cells on a short via model: beta at the top of the band is bounded by
    the grid's beta in FR-4 at the model's time step, beta at the bottom by the line's static
    eps_eff. options are those of via_model (growth, air_heights, x_core, f_max).
    """
    short = via_model(
        stackup, line_name, finest=finest, return_vias=False, line_cells=PML_CELLS + 1, **options
    )
    return line_cases.plane_spacing_cells(short.top, frequencies, min_beta_spacing)


def via_layout(spacing, gap, near=NEAR, shift=SHIFT):
    """The planes and the source of a via run (ViaLayout), from lengths in m.

    near is the distance from the via axis to the nearest plane of set N, shift that from set N to
    set F, and gap that from the outermost plane of set F to the source. spacing is in cells. Each
    length must be a whole number of cells, and the planes must lie beyond the graded part of z,
    where the cells are DZ long: a port needs equal cells (transmission.fit_port).
    """
    first = _whole_cells(near - Z_CORE, "near - Z_CORE")
    if first < 1:
        raise ValueError("the planes must lie beyond the graded part of z, more than Z_CORE out")
    starts = {"N": first, "F": first + _whole_cells(shift, "shift")}
    planes = {
        name: tuple(int(starts[name] + spacing * p) for p in range(PLANES)) for name in PORT_SETS
    }
    source = planes["F"][-1] + _whole_cells(gap, "gap")
    return ViaLayout(spacing, planes, source, source + GAP_CELLS + PML_CELLS)


def via_case_model(
    stackup,
    line_name,
    frequencies,
    *,
    finest,
    return_vias,
    gap,
    excite,
    near=NEAR,
    shift=SHIFT,
    spacing=None,
    min_beta_spacing=MIN_BETA_SPACING,
    **options,
):
    """A via model with the source on line `excite` and two sets of planes on each line.

    excite 0 puts the source on the top line, 1 on the bottom line (via_layout). Returns
    (via, ports, faces) for line_cases.two_port: the ports in pairs (top, bottom), set F first,
    then set N, and both faces at the via axis. The planes are spaced by port_spacing over the
    band of `frequencies`, or by `spacing` in m if given, for example shorter ports for a band
    that does not reach down to 0.25 GHz. options are those of via_model (growth, air_heights,
    x_core, f_max).
    """
    if spacing is None:
        spacing = port_spacing(
            stackup,
            line_name,
            frequencies,
            finest=finest,
            min_beta_spacing=min_beta_spacing,
            **options,
        )
    else:
        spacing = _whole_cells(spacing, "spacing")
    layout = via_layout(spacing, gap, near, shift)
    via = via_model(
        stackup,
        line_name,
        finest=finest,
        return_vias=return_vias,
        line_cells=layout.line_cells,
        **options,
    )
    z = via.model.lines[2]
    core = _row(z, Z_CORE) - via.axis  # cells from the axis to the end of the graded part

    def top_planes(cells):  # in increasing z, toward the via
        return [via.axis - core - n for n in reversed(cells)]

    def bottom_planes(cells):
        return [via.axis + core + n for n in cells]

    ports = []
    for name in PORT_SETS:
        ports.append(line3d.add_port(via.top, f"{name}.top", top_planes(layout.planes[name])))
        ports.append(
            line3d.add_port(via.bottom, f"{name}.bottom", bottom_planes(layout.planes[name]))
        )
    if excite == 0:
        line3d.add_mode_source(via.top, top_planes([layout.source])[0])
    elif excite == 1:
        line3d.add_mode_source(via.bottom, bottom_planes([layout.source])[0])
    else:
        raise ValueError("excite must be 0 (the top line) or 1 (the bottom line)")
    return via, tuple(ports), (via.axis, via.axis)


def via_case(
    make_solver,
    stackup,
    line_name,
    frequencies,
    *,
    finest,
    return_vias,
    gap,
    cap,
    quiet=QUIET,
    near=NEAR,
    shift=SHIFT,
    spacing=None,
    min_beta_spacing=MIN_BETA_SPACING,
    **options,
):
    """S of the via from one run per line (line_cases.two_port), referred to the via axis.

    Returns a TwoPortRun: s is that of set F, groups that of set F and of set N. Port 1 is the top
    line, port 2 the bottom line, and S is referred to the Zc of each line in the model, which
    are equal: the two lines are mirror images (test T23). The runs stop when the probes are quiet
    to `quiet`, after at least echo_steps (design log, B-018, B-019).
    """

    def build(excite):
        via, ports, faces = via_case_model(
            stackup,
            line_name,
            frequencies,
            finest=finest,
            return_vias=return_vias,
            gap=gap,
            excite=excite,
            near=near,
            shift=shift,
            spacing=spacing,
            min_beta_spacing=min_beta_spacing,
            **options,
        )
        return via.top, ports, faces

    return line_cases.two_port(
        make_solver, build, frequencies, cap=cap, quiet=quiet, min_beta_spacing=min_beta_spacing
    )


def board_lines_case_model(
    stackup,
    line_name,
    frequencies,
    *,
    finest,
    gaps,
    spacing=None,
    min_beta_spacing=MIN_BETA_SPACING,
    **options,
):
    """The board's lines without the via, with a source on each line and ports at several gaps.

    Laid out along z like line_cases.uniform_line, the same on both lines: the two sources at the
    same plane, and a port on each line gaps[n] after it, named f"top.port{n}" and
    f"bottom.port{n}". The planes are spaced over the band of `frequencies` on this model's own
    grid, or by `spacing` in m if given. Returns (lines, top_ports, bottom_ports). options are
    those of board_lines_model.
    """
    if spacing is None:
        short = board_lines_model(
            stackup, line_name, finest=finest, cells_z=2 * PML_CELLS + 1, **options
        )
        spacing = line_cases.plane_spacing_cells(short.top, frequencies, min_beta_spacing)
    else:
        spacing = _whole_cells(spacing, "spacing")
    source = PML_CELLS + GAP_CELLS
    planes = [source + _whole_cells(gap, "gap") + spacing * np.arange(PLANES) for gap in gaps]
    cells_z = max(p[-1] for p in planes) + GAP_CELLS + PML_CELLS
    lines = board_lines_model(stackup, line_name, finest=finest, cells_z=cells_z, **options)
    ports = {}
    for side, line_model in (("top", lines.top), ("bottom", lines.bottom)):
        line3d.add_mode_source(line_model, source)
        ports[side] = tuple(
            line3d.add_port(line_model, f"{side}.port{n}", p) for n, p in enumerate(planes)
        )
    return lines, ports["top"], ports["bottom"]


def board_lines(
    make_solver,
    stackup,
    line_name,
    frequencies,
    *,
    finest,
    gaps,
    cap,
    quiet,
    min_time=0.0,
    spacing=None,
    min_beta_spacing=MIN_BETA_SPACING,
    **options,
):
    """Both lines of the board without the via, run once with a source on each (test T23).

    Returns (top, bottom), a line_cases.LineRun for each line, with one fit per gap. They share
    the solver and the steps. The lines are mirror images of each other, so their fits must agree
    to rounding. The run lasts at least min_time, in s: the field that the x absorbing layer
    gives back at low frequencies arrives long after the probes are quiet (design log, B-019).
    """
    lines, top_ports, bottom_ports = board_lines_case_model(
        stackup,
        line_name,
        frequencies,
        finest=finest,
        gaps=gaps,
        spacing=spacing,
        min_beta_spacing=min_beta_spacing,
        **options,
    )
    solver = make_solver(lines.model)
    min_steps = int(np.ceil(min_time / lines.model.dt))
    steps = line3d.run_until_quiet(solver, lines.top, cap=cap, quiet=quiet, min_steps=min_steps)
    runs = []
    for line_model, ports in ((lines.top, top_ports), (lines.bottom, bottom_ports)):
        fits = tuple(
            line_cases.fit_line(
                solver, line_model, port, frequencies, min_beta_spacing=min_beta_spacing
            )
            for port in ports
        )
        runs.append(line_cases.LineRun(line_model, ports, solver, fits, steps))
    return tuple(runs)


# ---- what S of a via gives (design log, V-012) --------------------------------------------------


def plane_pair_power(s):
    """Fraction of the power from port 1 that leaves through neither port: 1 - |S11|^2 - |S21|^2.

    The model has no loss, so this is the power the via sends into the plane pairs, which carry it
    out through the absorbing layers. S must be referred to real impedances for |S|^2 to be power;
    the lines' Zc are real to about 3e-5 (results/phase4/via_lines.md, largest |Im Zc / Re Zc|),
    which this neglects.
    """
    return 1 - abs(s[:, 0, 0]) ** 2 - abs(s[:, 1, 0]) ** 2


def excess_delay(frequencies, s21):
    """Phase delay -angle(S21) / omega of the via in s, the angle unwrapped from the band's bottom.

    S is referred to the via axis on both lines, so all of this delay belongs to the via.
    """
    return -np.unwrap(np.angle(s21)) / (2 * np.pi * np.asarray(frequencies))


@dataclass(frozen=True)
class PiNetwork:
    """A shunt C/2, a series L and a shunt C/2, fitted to S (pi_network)."""

    capacitance: float  # F, both shunts together
    inductance: float  # H
    s: np.ndarray  # S of the network at the frequencies of the fit
    residual: float  # largest |S - S of the network| over those frequencies


def pi_network(frequencies, s, zc):
    """L and C of the network C/2 - L - C/2, fitted to the ABCD matrix of S (a report, V-012).

    The ABCD matrix of the network is [[1 + Z Y, Z], [Y (2 + Z Y), 1 + Z Y]] with Z = j omega L
    and Y = j omega C / 2. So B is Z, and (A - 1) / B, or (D - 1) / B, is Y; their mean is used.
    The fit is on these, not on S: L and C/2 are the least-squares slopes of Im B and Im Y against
    omega, lines through the origin. The residual is in S.
    S is referred to zc at both ports, as in transmission.s_to_abcd.
    """
    omega = 2 * np.pi * np.asarray(frequencies)
    abcd = s_to_abcd(s, zc)
    series = abcd[:, 0, 1]
    shunt = ((abcd[:, 0, 0] + abcd[:, 1, 1]) / 2 - 1) / series
    inductance = np.sum(omega * series.imag) / np.sum(omega**2)
    capacitance = 2 * np.sum(omega * shunt.imag) / np.sum(omega**2)
    network = pi_network_s(frequencies, capacitance, inductance, zc)
    return PiNetwork(capacitance, inductance, network, float(np.max(abs(network - s))))


def pi_network_s(frequencies, capacitance, inductance, zc):
    """S of the network C/2 - L - C/2, referred to zc at both ports."""
    omega = 2 * np.pi * np.asarray(frequencies)
    z, y = 1j * omega * inductance, 1j * omega * capacitance / 2
    one = np.ones_like(z)
    abcd = np.stack(
        [np.stack([one + z * y, z], axis=-1), np.stack([y * (2 + z * y), one + z * y], axis=-1)],
        axis=-2,
    )
    return abcd_to_s(abcd, zc)


def dc_intercepts(frequencies, s, top):
    """S at f = 0 from a fit a + b f + c f^2 to each entry over the frequencies up to `top` (T27).

    With return vias the via is a wire at DC, S = [[0, 1], [1, 0]]; this is how close the low band
    of a run comes to it.
    """
    frequencies = np.asarray(frequencies, dtype=float)
    low = frequencies <= top
    x = frequencies[low] / top
    basis = np.column_stack([np.ones(low.sum()), x, x**2])
    values = s[low].reshape(low.sum(), -1)
    coefficients, *_ = np.linalg.lstsq(basis.astype(complex), values, rcond=None)
    return coefficients[0].reshape(s.shape[1:])


def _whole_cells(length, name):
    """A length along z in whole cells of DZ; ValueError if it is not a whole number of them."""
    cells = round(length / line3d.DZ)
    if abs(length - cells * line3d.DZ) > 1e-9 * line3d.DZ:
        raise ValueError(f"{name} must be a whole number of cells of {line3d.DZ} m")
    return cells


# ---- the parts of the model ----------------------------------------------------------------------


def _per_axis(finest):
    """finest as (x, y, z): one length for all three axes, or three lengths."""
    return tuple(np.broadcast_to(finest, 3))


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


def dielectric_slabs(layers):
    """((y0, y1), eps_r) of every layer that is not air, through the whole of x and z."""
    slabs = []
    for index, board_layer in enumerate(layers):
        eps_r = _permittivity(layers, index)
        if eps_r != 1.0:
            slabs.append(((board_layer.y0, board_layer.y1), eps_r))
    return slabs


def copper_boxes(layers, trace_width, return_vias):
    """The traces, the vias with their pads, and the planes with their holes, as boxes (x, y, z).

    Each of x, y and z is a (low, high) range, infinite where the copper runs out of the model.
    Together the boxes are the copper at x >= 0; their mirror images are the rest of the board.
    """
    top, bottom = layers[0], layers[-1]
    trace = (-trace_width / 2, trace_width / 2)
    boxes = [
        (trace, (top.y0, top.y1), (-np.inf, 0.0)),
        (trace, (bottom.y0, bottom.y1), (0.0, np.inf)),
    ]
    centers = (0.0, RETURN_X) if return_vias else (0.0,)
    for x in centers:
        barrel = ((x - BARREL / 2, x + BARREL / 2), (-BARREL / 2, BARREL / 2))
        boxes.append((barrel[0], (bottom.y0, top.y1), barrel[1]))
        pad = ((x - PAD / 2, x + PAD / 2), (-PAD / 2, PAD / 2))
        for outer in (top, bottom):
            boxes.append((pad[0], (outer.y0, outer.y1), pad[1]))

    # A plane with a square hole around the signal via, as three boxes: beyond the hole in x, and
    # before and after it in z. The return vias pass through the plane without a hole.
    half = ANTIPAD / 2
    for board_layer in layers:
        if _is_copper(board_layer.layer, "plane"):
            y = (board_layer.y0, board_layer.y1)
            boxes.append(((half, np.inf), y, EVERYWHERE))
            boxes.append(((-np.inf, half), y, (-np.inf, -half)))
            boxes.append(((-np.inf, half), y, (half, np.inf)))
    return boxes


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
