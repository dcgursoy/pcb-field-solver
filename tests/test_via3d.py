"""The model of the via between the board's outer microstrips (Phase 4), and small runs of it.

T22 checks the model without a run. The runs are small versions of T23b (the two lines without the
via are mirror images) and of T24 and T25 (the via is reciprocal and passive), on the C++ CPU
solver in double precision, which needs the compiled module (conftest).
"""

from functools import cache
from pathlib import Path

import numpy as np
import pytest
import yaml

from pcbfield import line3d, line_cases, via3d
from pcbfield.fdtd_compiled import CompiledFdtd
from pcbfield.stackup import load_stackup, parse_stackup
from pcbfield.transmission import MIN_BETA_SPACING

MM = 1e-3
EXAMPLE = Path(__file__).parent.parent / "examples" / "stackups" / "six_layer.yaml"
STACKUP = load_stackup(EXAMPLE)
LINE = "se50_L1"
# The finest cells of the via's grids (D-032).
GRIDS = [g * MM for g in (0.08, 0.0566, 0.04, 0.0283, 0.02)]
LINE_CELLS = via3d.PML_CELLS + 5  # a short piece of line: the geometry lies around the via

# The geometry of D-032, written out here from the design log and the example file rather than
# taken from via3d. Heights in m, y = 0 in the middle of the 1.56 mm board.
WIDTH = 0.144 * MM  # se50_L1
SIDES = {"barrel": 0.25 * MM, "pad": 0.50 * MM, "antipad": 0.80 * MM}
RETURN_X = 1.0 * MM
LAYER_Y = {
    name: (low * MM, high * MM)
    for name, (low, high) in {
        "L1": (0.71, 0.78),
        "L2": (0.583, 0.618),
        "L3": (0.188, 0.223),
        "L4": (-0.223, -0.188),
        "L5": (-0.618, -0.583),
        "L6": (-0.78, -0.71),
    }.items()
}
# The model's box (D-032): magnetic walls 10 h = 0.92 mm beyond the outer copper, the absorbing
# layer of 10 cells starting at x = 2.5 mm, and z graded within 1 mm of the via axis.
WALL_Y = LAYER_Y["L1"][1] + 10 * 0.092 * MM
ABSORBING_X = 2.5 * MM
ABSORBING_CELLS = 10
Z_CORE = 1.0 * MM
TOLERANCE = 1e-12  # m, for positions on grid lines
FIELDS = ("Ex", "Ey", "Ez")


# The intervals between the edges of the copper along each axis; in y that is every layer of the
# board (D-035). The inner copper layers are left out: they are one cell thick on every grid.
NEAR_COPPER = {
    "x": [0, WIDTH / 2, *(side / 2 for side in SIDES.values())]
    + [RETURN_X + sign * SIDES[part] / 2 for sign, part in ((-1, "pad"), (-1, "barrel"))]
    + [RETURN_X + sign * SIDES[part] / 2 for sign, part in ((1, "barrel"), (1, "pad"))],
    "y": sorted(height for heights in LAYER_Y.values() for height in heights),
    "z": [0, *(side / 2 for side in SIDES.values())],
}
INNER_COPPER = [LAYER_Y[name] for name in ("L2", "L3", "L4", "L5")]
# What stays at 2 cells from 80 to 40 um: x from the trace's edge to the barrel's, and the outer
# copper in y.
UNREFINED_80_TO_40 = [
    ("x", WIDTH / 2, SIDES["barrel"] / 2),
    ("y", *LAYER_Y["L1"]),
    ("y", *LAYER_Y["L6"]),
]


@cache
def build(finest, return_vias):
    return via3d.via_model(
        STACKUP, LINE, finest=finest, return_vias=return_vias, line_cells=LINE_CELLS
    )


def inside(values, low, high):
    return (values >= low - TOLERANCE) & (values <= high + TOLERANCE)


def copper_at(x, y, z, return_vias):
    """True where the point (x, y, z) is copper, in the half model x >= 0.

    The top trace runs from -z to the via axis, the bottom one from the axis to +z. A via is a
    barrel from the bottom of L6 to the top of L1, with pads on L1 and L6; the return vias stand at
    x = RETURN_X. The planes L2, L4 and L5 are copper except in the open square of the antipad
    around the signal via, whose edge is copper. L3 has no copper.
    """
    l1, l6 = LAYER_Y["L1"], LAYER_Y["L6"]
    on_outer = inside(y, *l1) | inside(y, *l6)
    top_trace = inside(y, *l1) & (z <= TOLERANCE)
    bottom_trace = inside(y, *l6) & (z >= -TOLERANCE)
    copper = (x <= WIDTH / 2 + TOLERANCE) & (top_trace | bottom_trace)
    for center in (0.0, RETURN_X) if return_vias else (0.0,):

        def square(side, center=center):
            return inside(abs(x - center), 0, side / 2) & inside(abs(z), 0, side / 2)

        copper = copper | square(SIDES["barrel"]) & inside(y, l6[0], l1[1])
        copper = copper | square(SIDES["pad"]) & on_outer
    half = SIDES["antipad"] / 2
    hole = (x < half - TOLERANCE) & (abs(z) < half - TOLERANCE)
    for name in ("L2", "L4", "L5"):
        copper = copper | inside(y, *LAYER_Y[name]) & ~hole
    return copper


def edge_points(model, field):
    """x, y and z of the middles of the edges of a field component, shaped for broadcasting.

    The last entry along the field's own axis lies outside the grid and is left out.
    """
    axis = "xyz".index(field[1])
    points = []
    for n, line in enumerate(model.lines):
        values = (line[:-1] + line[1:]) / 2 if n == axis else line
        points.append(values.reshape([-1 if m == n else 1 for m in range(3)]))
    return points


def test_one_finest_cell_per_axis():
    """finest as (x, y, z) takes the lines of each axis from that cell's grid (B-020)."""
    finest = (0.04 * MM, 0.02 * MM, 0.08 * MM)
    mixed = via3d.via_model(
        STACKUP, LINE, finest=finest, return_vias=True, line_cells=LINE_CELLS
    ).model
    for axis, value in enumerate(finest):
        np.testing.assert_array_equal(mixed.lines[axis], build(value, True).model.lines[axis])


@pytest.mark.parametrize("return_vias", [False, True])
@pytest.mark.parametrize("finest", GRIDS)
def test_t22_the_copper_is_that_of_the_geometry(finest, return_vias):
    """T22: on every grid, exactly the edges inside copper (copper_at) are perfect conductors.

    An edge lies in copper if its middle does: every face of the copper is a grid line. This
    covers the barrel through all layers, the pads, the open antipads, the return vias joined to
    the planes, and no copper in L3. A few of these are also checked by name, so that the expected
    sets themselves cannot be empty where it matters.
    """
    via = build(finest, return_vias)
    model = via.model
    for field in FIELDS:
        axis = "xyz".index(field[1])
        inner = tuple(slice(0, -1) if n == axis else slice(None) for n in range(3))
        actual = model.is_pec[field]
        expected = copper_at(*edge_points(model, field), return_vias)
        assert np.array_equal(actual[inner], np.broadcast_to(expected, actual[inner].shape)), field
        assert not np.any(actual[tuple(-1 if n == axis else slice(None) for n in range(3))])

    x, y, z = model.lines
    k = via.axis
    through = inside(y, LAYER_Y["L6"][0], LAYER_Y["L1"][1])
    edges = np.append(through[:-1] & through[1:], False)  # the Ey edges from L6 to L1
    assert np.all(model.is_pec["Ey"][0, edges, k])  # the barrel, at x = 0
    for name in ("L2", "L4", "L5"):
        row = np.argmin(abs(y - LAYER_Y[name][1]))
        gap = np.flatnonzero((x > SIDES["barrel"] / 2) & (x < SIDES["antipad"] / 2))
        assert not np.any(model.is_pec["Ez"][gap, row, k])  # the antipad is open
        at_return = np.argmin(abs(x - RETURN_X))
        assert model.is_pec["Ez"][at_return, row, k]  # the plane at a return via's place
        assert model.is_pec["Ey"][at_return, row, k] == return_vias  # the return barrel
    l3 = inside(y, *LAYER_Y["L3"])
    half = SIDES["barrel"] / 2 + TOLERANCE
    outside_barrels = (x > half) & (abs(x - RETURN_X) > half)
    assert not np.any(model.is_pec["Ez"][outside_barrels][:, l3])  # L3 has only the barrels


@pytest.mark.parametrize("finest", GRIDS)
def test_t22_the_grid(finest):
    """T22: the lines of the grid on every grid, and the dielectrics.

    - The layers lie where the file puts them, and every edge of the copper is a grid line.
    - The two cases, with and without return vias, have the same grid.
    - The y lines from the bottom of L2 up are those from the top of L5 down, mirrored, exactly;
      so are the full grids of the two lines' regions.
    - Each inner copper layer is one cell thick.
    - No cell across the board is larger than LARGEST_CELL, the size of the equal absorbing cells
      on x; those on z are DZ, and so is the largest cell within Z_CORE of the axis.
    - The box: the y walls at WALL_Y, the x absorbing layer from ABSORBING_X, z mirrored exactly
      about the via axis, and an absorbing layer with alpha 0 (B-014) on x and z.
    """
    via = build(finest, True)
    x, y, z = via.model.lines
    for board_layer in via.layers:
        name = board_layer.layer.name
        if name in LAYER_Y:
            np.testing.assert_allclose(
                (board_layer.y0, board_layer.y1), LAYER_Y[name], rtol=0, atol=TOLERANCE
            )
    x_edges = [WIDTH / 2] + [side / 2 for side in SIDES.values()]
    x_edges += [RETURN_X + sign * SIDES[part] / 2 for sign in (-1, 1) for part in ("barrel", "pad")]
    z_edges = [0.0] + [sign * side / 2 for sign in (-1, 1) for side in SIDES.values()]
    y_edges = [height for heights in LAYER_Y.values() for height in heights]
    for lines, edges in ((x, x_edges), (y, y_edges), (z, z_edges)):
        for edge in edges:
            assert np.min(abs(lines - edge)) < TOLERANCE, edge

    other = build(finest, False).model.lines
    for lines, same in zip(via.model.lines, other, strict=True):
        np.testing.assert_array_equal(lines, same)

    top = y[y >= LAYER_Y["L2"][0] - TOLERANCE]
    bottom = y[y <= LAYER_Y["L5"][1] + TOLERANCE]
    np.testing.assert_array_equal(top, -bottom[::-1])
    np.testing.assert_array_equal(via.top.full_grid.y, via.bottom.full_grid.y)
    np.testing.assert_array_equal(via.top.full_grid.x, via.bottom.full_grid.x)

    for name in ("L2", "L3", "L4", "L5"):
        low, high = LAYER_Y[name]
        assert np.count_nonzero((y > low - TOLERANCE) & (y < high + TOLERANCE)) == 2, name

    cells = via3d.PML_CELLS
    largest = via3d.LARGEST_CELL * (1 + 1e-12)
    assert np.diff(x).max() <= largest and np.diff(y).max() <= largest
    np.testing.assert_allclose(np.diff(x)[-cells:], via3d.LARGEST_CELL, rtol=1e-12)
    for end in (np.diff(z)[:cells], np.diff(z)[-cells:]):
        np.testing.assert_allclose(end, line3d.DZ, rtol=1e-12)
    assert x[0] == 0.0 and z[via.axis] == 0.0
    np.testing.assert_array_equal(z, -z[::-1])
    core = np.diff(z)[abs(z[:-1] + z[1:]) / 2 < Z_CORE]
    assert core.max() <= line3d.DZ * (1 + 1e-12)
    np.testing.assert_allclose((y[0], y[-1]), (-WALL_Y, WALL_Y), rtol=0, atol=TOLERANCE)
    assert abs(x[-ABSORBING_CELLS - 1] - ABSORBING_X) < TOLERANCE
    assert via.model.pml_cells == (ABSORBING_CELLS, 0, ABSORBING_CELLS)
    assert via.model.cpml_alpha == 0.0

    # FR-4 (4.2) from the bottom of L1 to the top of L6, in the antipads too; air in the outer
    # copper layers and beyond them.
    centers = (y[:-1] + y[1:]) / 2
    board = (centers > LAYER_Y["L6"][1]) & (centers < LAYER_Y["L1"][0])
    expected = np.where(board, 4.2, 1.0)[None, :, None]
    assert np.array_equal(via.model.eps_r, np.broadcast_to(expected, via.model.eps_r.shape))
    assert via.model.boundaries == (("pmc", "cpml"), ("pmc", "pmc"), ("cpml", "cpml"))


def cells_near_copper(finest):
    """{(axis, low, high): number of cells} of every interval of NEAR_COPPER on a grid."""
    cells = {}
    for axis, lines in zip("xyz", build(finest, True).model.lines, strict=True):
        edges = NEAR_COPPER[axis]
        for low, high in zip(edges[:-1], edges[1:], strict=True):
            if (low, high) not in INNER_COPPER:
                cells[axis, low, high] = np.count_nonzero(inside(lines, low, high)) - 1
    return cells


def test_the_grids_of_t28_refine_every_axis():
    """The second set of T28 (D-035): 40 to 20 um adds cells to every interval near the copper, in
    x, y and z; 80 to 40 um does too, except in UNREFINED_80_TO_40.

    The first set of grids changed only y under the traces in its last step (B-020), so its d2 said
    nothing about x and z.
    """
    coarse, middle, fine = (cells_near_copper(g * MM) for g in (0.08, 0.04, 0.02))
    assert [key for key in fine if fine[key] <= middle[key]] == []
    unrefined = [key for key in fine if middle[key] <= coarse[key]]
    assert sorted(unrefined) == sorted(UNREFINED_80_TO_40)
    under_trace = ("y", LAYER_Y["L2"][1], LAYER_Y["L1"][0])
    assert [cells[under_trace] for cells in (coarse, middle, fine)] == [2, 4, 6]


@pytest.mark.parametrize("finest", GRIDS)
def test_t22_the_static_field_gives_1_volt_on_both_lines(finest):
    """T22: V of the embedded static field is 1 on the top and the bottom trace, to 1e-12.

    The top line's path runs up from L2, the bottom line's down from L5, at a plane of the port
    region; both meet their trace.
    """
    via = build(finest, True)
    for line_model in (via.top, via.bottom):
        ex, ey = line3d.static_field(line_model, (1.0,))
        name = f"V.{line_model.plane}"
        line3d.add_voltage_probe(line_model, name, via3d.PML_CELLS + 1)
        points = via.model.probes[name]
        voltage = np.sum(points.weights * ey[points.i, points.j])
        assert abs(voltage - 1) < 1e-12
        nodes = line3d.trace_nodes(line_model)
        assert nodes.mirrored and nodes.i0 == 0
    assert via.top.plane_row == np.argmin(abs(via.model.lines[1] - LAYER_Y["L2"][1]))
    assert via.bottom.plane_row == np.argmin(abs(via.model.lines[1] - LAYER_Y["L5"][0]))


def test_run_size_is_that_of_the_model_with_a_source():
    """Cells and dt are the model's, and echo_steps is line_cases.echo_steps once a source is in."""
    via = via3d.via_model(STACKUP, LINE, finest=GRIDS[0], return_vias=True, line_cells=30)
    size = via3d.run_size(via)
    assert size.cells == np.prod(via.model.cells)
    assert size.dt == via.model.dt
    line3d.add_mode_source(via.top, via3d.PML_CELLS + 2)
    assert size.echo_steps == line_cases.echo_steps(via.top)


def test_invalid_via_models_are_rejected():
    """Outer layers that do not mirror, a line not on the top, too short a line, too long cells."""
    kwargs = {"finest": GRIDS[0], "return_vias": True, "line_cells": LINE_CELLS}
    data = yaml.safe_load(EXAMPLE.read_text())
    for layer in data["layers"]:
        if layer["name"] == "PP3":
            layer["dielectric"] = 0.100
        if layer["name"] == "PP2":
            layer["dielectric"] = 0.368  # keeps the total
    with pytest.raises(ValueError, match="mirror"):
        via3d.via_model(parse_stackup(data), LINE, **kwargs)
    with pytest.raises(ValueError, match="top layer"):
        via3d.via_model(STACKUP, "diff100_L3", **kwargs)
    with pytest.raises(ValueError, match="line_cells"):
        via3d.via_model(STACKUP, LINE, **{**kwargs, "line_cells": via3d.PML_CELLS})
    with pytest.raises(ValueError, match="wavelengths"):
        via3d.via_model(STACKUP, LINE, f_max=100e9, **kwargs)


# ---- runs (design log, D-033) --------------------------------------------------------------------

# The band of the production runs (0.25 to 20 GHz) and that of the small runs here, 4 to 20 GHz.
BAND = np.arange(5, 401) * 0.05e9
SMALL_BAND = np.arange(16, 81) * 0.25e9
# A small via model (plan of Phase 4, section 6): cells of 0.08 mm, the walls 5 h beyond the outer
# copper, the x absorbing layer from 1.5 mm. Its ports are short, which the band from 4 GHz allows:
# planes 0.5 mm apart (beta spacing 0.075 at 4 GHz), the nearest 1.5 mm from the via axis, set F
# 0.5 mm further out, and the source 0.5 mm beyond set F.
SMALL = {"air_heights": 5, "x_core": 1.5 * MM}
SMALL_LAYOUT = {"near": 1.5 * MM, "shift": 0.5 * MM, "spacing": 0.5 * MM, "gap": 0.5 * MM}
# The limits of T24 and T25 (plan of Phase 4, section 5).
T24_LIMIT = 1e-3
T25_LIMIT = 1e-3


def cpu_float64(model):
    return CompiledFdtd(model, "cpu", np.float64)


def plane_distances(model, port):
    """Distances of the planes of a port from the via axis, z = 0, in cells of DZ."""
    return np.round(abs(model.lines[2][list(port.planes)]) / line3d.DZ).astype(int)


def source_planes(model):
    return sorted({int(k) for source in model.sources for k in source.points.k})


@pytest.mark.parametrize("excite", [0, 1])
def test_via_case_layout(excite):
    """The planes and the source along z (via_layout, D-033), on both lines alike.

    Set N starts `near` from the axis, set F `shift` further out, each with five planes at the
    spacing, in increasing z on both lines; the source lies `gap` beyond the outermost plane of
    set F, on line `excite`, and the absorbing layer starts 10 cells beyond it. The ports come as
    (top, bottom) pairs, set F first, and both reference planes lie at the via axis.
    """
    via, ports, faces = via3d.via_case_model(
        STACKUP, LINE, SMALL_BAND, finest=GRIDS[0], return_vias=True, excite=excite, **SMALL_LAYOUT
    )
    model = via.model
    z = model.lines[2]
    assert faces == (via.axis, via.axis) and z[via.axis] == 0.0
    assert [port.name for port in ports] == ["F.top", "F.bottom", "N.top", "N.bottom"]
    first = {"N": 15, "F": 20}  # 1.5 mm and 2.0 mm, in cells of 0.1 mm
    for n, port in enumerate(ports):
        assert np.all(np.diff(port.planes) > 0)  # in increasing z
        assert np.all((z[list(port.planes)] < 0) == (n % 2 == 0))  # top line at z < 0
        distances = sorted(plane_distances(model, port))
        assert distances == [first[port.name[0]] + 5 * p for p in range(5)], port.name
        # The cells on both sides of every plane are DZ long, as a port needs.
        cells = model.widths[2][[k + d for k in port.planes for d in (-1, 0)]]
        np.testing.assert_allclose(cells, line3d.DZ, rtol=1e-12)
        # The voltage path runs on the port's own line: from L2 up, or from L5 down.
        points = model.probes[f"{port.name}.V0"]
        y = model.lines[1][points.j]
        assert np.all(y > 0) if n % 2 == 0 else np.all(y < 0)

    (source,) = source_planes(model)
    assert (z[source] < 0) == (excite == 0)
    assert round(abs(z[source]) / line3d.DZ) == first["F"] + 4 * 5 + 5
    near_end = source if excite == 0 else model.cells[2] - source
    assert near_end == model.pml_cells[2] + line_cases.GAP_CELLS
    # The model is the same for both sources, mirrored about the axis.
    np.testing.assert_array_equal(z, -z[::-1])


def test_via_case_spaces_the_planes_for_the_band():
    """Without a given spacing, the planes are as far apart as the band allows, from 0.25 GHz.

    29 cells: beta spacing at 20 GHz stays below 0.8 pi with the grid's beta in FR-4, and at
    0.25 GHz above via3d.MIN_BETA_SPACING with the line's static eps_eff. Phase 3's lower bound,
    0.1, leaves no spacing for this band.
    """
    spacing = via3d.port_spacing(
        STACKUP, LINE, BAND, finest=GRIDS[0], min_beta_spacing=via3d.MIN_BETA_SPACING
    )
    assert spacing == 29
    via, ports, _ = via3d.via_case_model(
        STACKUP, LINE, BAND, finest=GRIDS[0], return_vias=False, gap=2 * MM, excite=0
    )
    assert np.all(np.diff(ports[0].planes) == spacing)
    assert sorted(plane_distances(via.model, ports[2]))[0] == 30  # set N 3 mm from the axis
    assert sorted(plane_distances(via.model, ports[0]))[0] == 45  # set F 4.5 mm from the axis
    with pytest.raises(ValueError, match="plane spacing"):
        via3d.port_spacing(STACKUP, LINE, BAND, finest=GRIDS[0], min_beta_spacing=MIN_BETA_SPACING)


def test_invalid_via_cases_are_rejected():
    """Planes in the graded part of z, lengths that are not whole cells, an unknown source."""
    kwargs = {"finest": GRIDS[0], "return_vias": True, "excite": 0, **SMALL_LAYOUT}
    with pytest.raises(ValueError, match="graded part"):
        via3d.via_case_model(STACKUP, LINE, SMALL_BAND, **{**kwargs, "near": Z_CORE})
    for name in ("near", "shift", "gap", "spacing"):
        with pytest.raises(ValueError, match="whole number"):
            value = SMALL_LAYOUT[name] + 0.05 * MM
            via3d.via_case_model(STACKUP, LINE, SMALL_BAND, **{**kwargs, name: value})
    with pytest.raises(ValueError, match="excite"):
        via3d.via_case_model(STACKUP, LINE, SMALL_BAND, **{**kwargs, "excite": 2})


def test_board_lines_are_the_via_model_without_the_via():
    """board_lines_model: the via model's grid across the board, both traces along all of z, the
    planes without holes, no via; the sources at the same plane of both lines and a port on each
    at every gap."""
    gaps = (1 * MM, 3 * MM)
    lines, top, bottom = via3d.board_lines_case_model(
        STACKUP, LINE, SMALL_BAND, finest=GRIDS[0], gaps=gaps, spacing=0.5 * MM, **SMALL
    )
    via = via3d.via_model(STACKUP, LINE, finest=GRIDS[0], return_vias=True, line_cells=11, **SMALL)
    model = lines.model
    for axis in (0, 1):
        np.testing.assert_array_equal(model.lines[axis], via.model.lines[axis])
    np.testing.assert_allclose(np.diff(model.lines[2]), line3d.DZ, rtol=1e-12)
    assert model.boundaries == via.model.boundaries
    np.testing.assert_array_equal(model.eps_r[:, :, 0], via.model.eps_r[:, :, 0])

    # Far from the via axis the via model has the copper of the lines' model on each line's side:
    # the top trace before the axis, the bottom one behind it.
    y = model.lines[1]
    for field in FIELDS:
        copper = model.is_pec[field]
        along = copper[:, :, :-1] if field == "Ez" else copper  # the last Ez lies outside the grid
        assert np.all(along == copper[:, :, 1:2]), field  # the same at every plane, ends included
        last = via.model.shape[2] - 2
        for k, side in ((1, y > 0), (last, y < 0)):
            assert np.array_equal(copper[:, side, 1], via.model.is_pec[field][:, side, k]), field
    for name in ("L1", "L6"):
        row = np.argmin(abs(y - LAYER_Y[name][1]))
        assert np.all(model.is_pec["Ez"][0, row, :-1])  # both traces along all of z

    (source,) = source_planes(model)
    for ports in (top, bottom):
        assert [port.planes[0] - source for port in ports] == [10, 30]
        assert all(np.all(np.diff(port.planes) == 5) for port in ports)
    rows = [sorted({int(j) for j in s.points.j}) for s in model.sources]
    assert any(min(r) > len(model.lines[1]) // 2 for r in rows)  # a source on the top line
    assert any(max(r) < len(model.lines[1]) // 2 for r in rows)  # and one on the bottom line


def test_board_lines_are_mirror_images(cuda_module):
    """Small T23b: the two lines without the via, run together, give the same fits to 1e-9.

    The bottom line is the top line mirrored about the middle of the board, on a mirrored grid,
    with its own source mirrored too. Its voltage path runs down from L5 and its field is the top
    line's with Ey negated, so a wrong sign or row of the line "above" shows here, far above the
    rounding of the run. The run is quiet after 6000 steps; min_time makes it last 8000 (about
    25 s). Measured: 3.3e-16 in Zc and 1.1e-16 in gamma.
    """
    top, bottom = via3d.board_lines(
        cpu_float64,
        STACKUP,
        LINE,
        SMALL_BAND,
        finest=GRIDS[0],
        gaps=(1 * MM,),
        spacing=0.5 * MM,
        cap=30000,
        quiet=1e-3,
        min_time=0.48e-9,  # 7032 steps of 6.826e-14 s: 8000 in chunks of 2000, not 6000
        **SMALL,
    )
    assert top.solver is bottom.solver
    assert top.steps == 8000
    for fit, mirror in zip(top.fits, bottom.fits, strict=True):
        assert np.max(abs(mirror.zc / fit.zc - 1)) <= 1e-9
        assert np.max(abs(mirror.gamma / fit.gamma - 1)) <= 1e-9
        assert np.all(fit.valid)
        # 47.12 ohm on these coarse cells with walls at 5 h: the fit saw the line, not noise.
        assert abs(fit.zc[0].real - 47.12) < 0.01


def test_small_via_is_reciprocal_and_passive(cuda_module):
    """Small T24 and T25: the via with return vias, cells of 0.08 mm, 4 to 20 GHz.

    S comes from one run per line and is referred to each line's own Zc. A port normalized
    differently from the other makes S12 differ from S21. The ports of the two sets mixed up do
    not, as both sets are referred to the axis; the port order in test_via_case_layout and
    test_two_port_s_takes_each_pair_of_ports_on_its_own in test_line_cases.py catch that. A
    wrong port scale or an absorbing layer that gives energy back shows as gain. Measured:
    |S12 - S21| 7.2e-6 (set F) and 2.7e-5 (set N), the largest singular value of S 1 - 9.1e-5 and
    1 - 6.0e-5, and |S21| at least 0.900. Each run lasts at least echo_steps (B-018); both stop
    after 6000 steps, together about 50 s on the laptop.
    """
    two = via3d.via_case(
        cpu_float64,
        STACKUP,
        LINE,
        SMALL_BAND,
        finest=GRIDS[0],
        return_vias=True,
        cap=60000,
        quiet=1e-4,  # the runs of this small band are long enough with it (B-019 is below 1 GHz)
        **SMALL_LAYOUT,
        **SMALL,
    )
    assert len(two.groups) == 2 and two.s is two.groups[0]
    for run in two.runs:
        assert run.steps >= line_cases.echo_steps(run.line_model)
        assert len(run.fits) == 4
    for s in two.groups:
        assert np.max(abs(s[:, 0, 1] - s[:, 1, 0])) <= T24_LIMIT
        assert np.max(np.linalg.svd(s, compute_uv=False)) <= 1 + T25_LIMIT
        assert np.min(abs(s[:, 1, 0])) > 0.85  # most of the wave gets through


# ---- what S of a via gives (design log, V-012) --------------------------------------------------

LOW_BAND = np.arange(5, 101) * 0.05e9  # 0.25 to 5 GHz, the band of the pi network


def pi_reference(frequencies, capacitance, inductance, z0, resistance=0.0, share=0.5):
    """S of C/2 - L - C/2 from its admittance matrix, S = (1 - z0 Y)(1 + z0 Y)^-1, for a real z0.

    Written without ABCD matrices, so that it checks via3d's route through them. A resistance in
    series with L makes the network lossy; a share of C at port 1 other than half, asymmetric.
    """
    omega = 2 * np.pi * frequencies
    series = 1 / (resistance + 1j * omega * inductance)
    y = np.empty((len(frequencies), 2, 2), dtype=complex)
    y[:, 0, 0] = 1j * omega * capacitance * share + series
    y[:, 1, 1] = 1j * omega * capacitance * (1 - share) + series
    y[:, 0, 1] = y[:, 1, 0] = -series
    one = np.eye(2)
    return (one - z0 * y) @ np.linalg.inv(one + z0 * y)


def test_pi_network_finds_the_elements_of_a_pi_network():
    """S of a pi network of 0.6 pF and 1.2 nH between lines of 48.2 ohm gives back both, exactly."""
    s = pi_reference(LOW_BAND, 0.6e-12, 1.2e-9, 48.2)
    fit = via3d.pi_network(LOW_BAND, s, 48.2)
    assert abs(fit.capacitance / 0.6e-12 - 1) < 1e-12
    assert abs(fit.inductance / 1.2e-9 - 1) < 1e-12
    assert fit.residual < 1e-12
    np.testing.assert_allclose(via3d.pi_network_s(LOW_BAND, 0.6e-12, 1.2e-9, 48.2), s, atol=1e-14)
    # A plain wire with a delay is no pi network: the residual shows it.
    delay = np.exp(-2j * np.pi * LOW_BAND * 20e-12)
    wire = np.zeros((len(LOW_BAND), 2, 2), dtype=complex)
    wire[:, 0, 1] = wire[:, 1, 0] = delay
    assert via3d.pi_network(LOW_BAND, wire, 48.2).residual > 1e-2
    # With 2 ohm in series with L, L and C still come from the imaginary parts alone.
    lossy = via3d.pi_network(LOW_BAND, pi_reference(LOW_BAND, 0.6e-12, 1.2e-9, 48.2, 2.0), 48.2)
    assert abs(lossy.capacitance / 0.6e-12 - 1) < 1e-12
    assert abs(lossy.inductance / 1.2e-9 - 1) < 1e-12
    assert lossy.residual > 1e-2
    # With a third of C at port 1, so that S11 and S22 differ, the fit still finds all of C.
    uneven = pi_reference(LOW_BAND, 0.6e-12, 1.2e-9, 48.2, share=1 / 3)
    assert np.max(abs(uneven[:, 0, 0] - uneven[:, 1, 1])) > 1e-2
    fit = via3d.pi_network(LOW_BAND, uneven, 48.2)
    assert abs(fit.capacitance / 0.6e-12 - 1) < 1e-12
    assert abs(fit.inductance / 1.2e-9 - 1) < 1e-12


def test_dc_intercepts_of_a_quadratic():
    """Each entry a + b f + c f^2 up to 2 GHz gives back a; what lies above 2 GHz is not fitted."""
    f = BAND
    a = np.array([[0.01 - 0.02j, 0.99 + 0.01j], [0.98 - 0.03j, -0.02 + 0.005j]])
    b = np.array([[0.3j, -0.2], [0.1, 0.05 - 0.4j]]) / 1e9
    c = np.array([[-0.02, 0.01j], [0.03, -0.01]]) / 1e18
    s = a + b * f[:, None, None] + c * f[:, None, None] ** 2
    s[f > 2e9] = 5.0
    np.testing.assert_allclose(via3d.dc_intercepts(f, s, 2e9), a, atol=1e-12)


def test_plane_pair_power_and_excess_delay():
    """Power: zero for a lossless network, 1 - |S11|^2 - |S21|^2 otherwise. Delay: that of a
    delay line, also where the angle of S21 has passed -pi and where the delay grows with f (the
    phase delay, not the group delay)."""
    lossless = pi_reference(BAND, 0.6e-12, 1.2e-9, 48.2)
    assert np.max(abs(via3d.plane_pair_power(lossless))) < 1e-14
    lossy = np.zeros((1, 2, 2), dtype=complex)
    lossy[0, 0, 0], lossy[0, 1, 0] = 0.3j, -0.8
    assert abs(via3d.plane_pair_power(lossy)[0] - (1 - 0.09 - 0.64)) < 1e-15
    delay = 60e-12 + 5e-12 * (BAND / 20e9) ** 2  # 1.3 turns of the angle at 20 GHz
    s21 = 0.9 * np.exp(-2j * np.pi * BAND * delay)
    np.testing.assert_allclose(via3d.excess_delay(BAND, s21), delay, rtol=1e-12)
