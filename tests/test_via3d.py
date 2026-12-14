"""The model of the via between the board's outer microstrips (Phase 4), without a run (T22)."""

from functools import cache
from pathlib import Path

import numpy as np
import pytest
import yaml

from pcbfield import line3d, line_cases, via3d
from pcbfield.stackup import load_stackup, parse_stackup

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
