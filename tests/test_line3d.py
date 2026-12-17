"""Line models along z (Phase 3): the extruded model and its V and I probes, without long runs."""

from types import SimpleNamespace

import numpy as np
import pytest

from pcbfield import line3d
from pcbfield.cross_section import CrossSection, Layer, Rect, microstrip, stripline
from pcbfield.fdtd_model import C0, ETA0, FdtdModel
from pcbfield.fdtd_numpy import NumpyFdtd
from pcbfield.grid import make_grid
from pcbfield.laplace import FREE, LaplaceSolver
from pcbfield.signals import spectrum

MM = 1e-3
F_MAX = 20e9
CELLS_Z = 24  # 10 absorbing cells at each end and 4 between them
K = CELLS_Z // 2  # a plane between the absorbing layers

# name: (section, finest cell across the line)
CASES = {
    "stripline": (stripline(0.2 * MM, 0.6 * MM, 0.035 * MM, 4.2, margin=3), 0.04 * MM),
    "microstrip": (microstrip(0.15 * MM, 0.092 * MM, 0.070 * MM, 4.2, margin=10), 0.04 * MM),
    "microstrip, open walls": (
        microstrip(0.15 * MM, 0.092 * MM, 0.070 * MM, 4.2, margin=10, walls="open"),
        0.04 * MM,
    ),
    # A trace without thickness, the strip of the Kirschning-Jansen comparison.
    "thin strip": (microstrip(0.254 * MM, 0.254 * MM, 0.0, 10.2, margin=5), 0.0254 * MM),
    "pair": (
        stripline(0.15 * MM, 0.771 * MM, 0.035 * MM, 4.2, spacing=0.2 * MM, margin=2),
        0.04 * MM,
    ),
}
# make_grid puts the middle line of this one at -6.8e-21 m instead of 0, which mirrored_grid fixes.
GRID_CASES = dict(
    CASES, narrow=(microstrip(0.11 * MM, 0.092 * MM, 0.070 * MM, 4.2, margin=10), 0.04 * MM)
)
MODELS = [
    (name, symmetry)
    for name, (section, _) in CASES.items()
    for symmetry in (("none", "even", "odd") if len(section.signals) == 2 else ("none", "even"))
]


def build(name, symmetry):
    section, finest = CASES[name]
    return line3d.extrude(section, CELLS_Z, finest=finest, f_max=F_MAX, symmetry=symmetry)


def voltages(line_model):
    """1 V on a single trace; 1 V and -1 V (odd, and the full model) or 1 V and 1 V on a pair.

    For a pair the trace at x > 0 is the second one and carries 1 V; the first one gets the
    other voltage.
    """
    if len(line_model.section.signals) == 1:
        return (1.0,)
    other = -1.0 if line_model.symmetry in ("none", "odd") else 1.0
    return (other, 1.0)


def traces_in(line_model):
    """Numbers of the traces that the model holds, not only as a mirror image."""
    count = len(line_model.section.signals)
    return range(count) if line_model.symmetry == "none" or count == 1 else [count - 1]


def probe_value(model, name, fields):
    """The weighted sum that a solver records for a probe, taken from the given fields."""
    points = model.probes[name]
    return np.sum(points.weights * fields[points.field][points.i, points.j, points.k])


def current_value(model, name, fields):
    return probe_value(model, name + line3d.HX, fields) + probe_value(
        model, name + line3d.HY, fields
    )


@pytest.mark.parametrize("name", GRID_CASES)
def test_mirrored_grid_is_exact(name):
    """The full grid is exactly symmetric, and a half model has exactly its lines at x >= 0.

    The lines are still make_grid's, to rounding, so they lie on every edge of the geometry.
    """
    section, finest = GRID_CASES[name]
    if name == "narrow":
        assert 0 < abs(make_grid(section, finest).x).min() < 1e-9 * finest
    full = line3d.extrude(section, CELLS_Z, finest=finest, f_max=F_MAX)
    half = line3d.extrude(section, CELLS_Z, finest=finest, f_max=F_MAX, symmetry="even")
    x = full.full_grid.x
    np.testing.assert_array_equal(x, -x[::-1])
    assert x[len(x) // 2] == 0.0
    np.testing.assert_array_equal(full.model.lines[0], x)
    np.testing.assert_array_equal(half.model.lines[0], x[half.first_column :])
    assert half.model.lines[0][0] == 0.0

    reference = make_grid(section, finest)
    np.testing.assert_allclose(x, reference.x, rtol=0, atol=1e-9 * finest)
    np.testing.assert_array_equal(full.model.lines[1], reference.y)
    edges = [e for s in section.signals for e in (s.x0, s.x1)] + [section.box.x0, section.box.x1]
    assert all(np.min(abs(x - edge)) < 1e-9 * finest for edge in edges)


def test_mirrored_grid_needs_a_line_at_zero():
    """A section that is not symmetric has no line at x = 0, which mirrored_grid notices."""
    section = CrossSection(Rect(-1, 2, 0, 1), (Rect(0.2, 0.6, 0.4, 0.5),), ())
    with pytest.raises(ValueError, match="x = 0"):
        line3d.mirrored_grid(section, 0.05)


@pytest.mark.parametrize(("name", "symmetry"), MODELS)
def test_conductors_are_those_of_the_laplace_solver(name, symmetry):
    """The fixed E edges of a plane are those between conducting nodes of the Laplace solver.

    A node conducts if Laplace labels it as ground or as a trace. In a half model, the electric
    wall of the odd mode adds the nodes at x = 0 for Ey and Ez. This guards against a trace that
    loses a row of nodes (design log, B-006) or a wall of the wrong kind.
    """
    line_model = build(name, symmetry)
    labels = LaplaceSolver(line_model.section, line_model.full_grid).labels
    conducts = labels.reshape(len(line_model.full_grid.x), -1)[line_model.first_column :] != FREE
    on_wall = np.zeros_like(conducts)
    if symmetry == "odd":
        on_wall[0, :] = True

    coefficients = line_model.model.e_coefficients()
    fixed = {field: cb[:, :, K] == 0 for field, (_, cb) in coefficients.items()}
    np.testing.assert_array_equal(fixed["Ez"], conducts | on_wall)
    np.testing.assert_array_equal(fixed["Ex"][:-1], conducts[:-1] & conducts[1:])
    expected_ey = (conducts[:, :-1] & conducts[:, 1:]) | on_wall[:, 1:]
    np.testing.assert_array_equal(fixed["Ey"][:, :-1], expected_ey)
    # The traces run through the absorbing layers to the wall behind them.
    for k in (0, CELLS_Z - 1):
        np.testing.assert_array_equal(coefficients["Ez"][1][:, :, k] == 0, conducts | on_wall)


@pytest.mark.parametrize(("name", "symmetry"), MODELS)
@pytest.mark.parametrize("dielectric", [False, True])
def test_voltage_of_the_static_field_is_that_of_the_trace(name, symmetry, dielectric):
    """Ey of the Laplace potential, set into the model, gives the trace's voltage at every plane.

    The probe sums the differences of the potential from the ground plane up to the trace. This
    checks its sign, its first and last edge, and that a half model reads the right half. Every
    column under the trace would give the same here, so the path's column is checked directly:
    at high frequency V depends on the path, and openEMS is compared on this one.
    """
    line_model = build(name, symmetry)
    trace_voltages = voltages(line_model)
    ex, ey = line3d.static_field(line_model, trace_voltages, dielectric)
    fields = {"Ey": np.repeat(ey[:, :, None], CELLS_Z + 1, axis=2)}
    x = line_model.model.lines[0]
    for trace in traces_in(line_model):
        signal = line_model.section.signals[trace]
        for k in (K, CELLS_Z):
            line3d.add_voltage_probe(line_model, f"V{trace},{k}", k, trace)
            value = probe_value(line_model.model, f"V{trace},{k}", fields)
            assert abs(value - trace_voltages[trace]) < 1e-12
            points = line_model.model.probes[f"V{trace},{k}"]
            np.testing.assert_allclose(x[points.i], (signal.x0 + signal.x1) / 2, atol=1e-12)
            np.testing.assert_array_equal(points.k, k)


@pytest.mark.parametrize(("name", "symmetry"), MODELS)
@pytest.mark.parametrize("dielectric", [False, True])
def test_static_field_is_curl_free_and_obeys_gauss(name, symmetry, dielectric):
    """Ex and Ey of static_field are the field of a potential, with no charge at a free node.

    Curl free: around every cell the sum of E times the side length is zero. Gauss: the flux of
    eps E out of the cell around every free node is zero, with eps the solver's own average around
    each edge, c dt / cb, or 1 without the dielectric. The transverse operators of the FDTD solver
    and of Laplace are the same, so both hold to rounding. The mode source is made from this field.
    """
    line_model = build(name, symmetry)
    model = line_model.model
    ex, ey = line3d.static_field(line_model, voltages(line_model), dielectric)
    dx, dy = model.widths[0][:, None], model.widths[1][None, :]
    circulation = (ex[:-1, :-1] - ex[:-1, 1:]) * dx + (ey[1:, :-1] - ey[:-1, :-1]) * dy
    assert np.max(abs(circulation)) < 1e-12

    coefficients = model.e_coefficients()
    eps = {}
    for field in ("Ex", "Ey"):
        cb = coefficients[field][1][:, :, K]
        free = cb > 0
        eps[field] = np.where(free, C0 * model.dt / np.where(free, cb, 1.0), 0.0)
        if not dielectric:
            eps[field] = free.astype(float)
    dual_x, dual_y = (spacing[1] for spacing in model.spacings()[:2])
    flux_x = eps["Ex"] * ex * dual_y[None, :]
    flux_y = eps["Ey"] * ey * dual_x[:, None]
    out = np.diff(flux_x, axis=0, prepend=0.0) + np.diff(flux_y, axis=1, prepend=0.0)
    free_nodes = coefficients["Ez"][1][:, :, K] > 0
    assert np.max(abs(out[free_nodes])) < 1e-9 * np.max(abs(flux_y))


@pytest.mark.parametrize(("name", "symmetry"), MODELS)
def test_current_loop_is_the_curl_of_the_solver_inside_it(name, symmetry):
    """For any h, the loop sum equals (curl h)_z times the area, summed over the Ez edges inside.

    That is the discrete Stokes theorem, with the curl that the NumPy solver puts into its Ez
    update. One step of a solver without conductors, started with random h and zero E, leaves h
    unchanged and sets Ez = c dt (curl h)_z. A half loop at the magnetic wall is doubled.
    """
    line_model = build(name, symmetry)
    model = line_model.model
    rng = np.random.default_rng(5)
    h = {field: rng.standard_normal(model.shape) for field in ("Hx", "Hy")}

    empty = FdtdModel(*model.lines, boundaries=model.boundaries, pml_cells=model.pml_cells[2])
    solver = NumpyFdtd(empty)
    for field, values in h.items():
        solver.set_field(field, values)
    solver.run(1)
    np.testing.assert_array_equal(solver.field("Hx"), h["Hx"])
    curl = solver.field("Ez")[:, :, K] / (C0 * model.dt)

    dual_x, dual_y = (spacing[1] for spacing in model.spacings()[:2])
    for trace in traces_in(line_model):
        nodes = line3d.trace_nodes(line_model, trace)
        inside = np.s_[nodes.i0 : nodes.i1 + 1, nodes.j0 : nodes.j1 + 1]
        area = dual_x[:, None] * dual_y[None, :]
        enclosed = np.sum(curl[inside] * area[inside]) / ETA0
        line3d.add_current_probe(line_model, f"I{trace}", K, trace)
        measured = current_value(model, f"I{trace}", h)
        assert nodes.mirrored == (symmetry == "even" and len(line_model.section.signals) == 1)
        factor = 2 if nodes.mirrored else 1
        assert abs(measured - factor * enclosed) <= 1e-12 * abs(measured)


@pytest.mark.parametrize("name", ["stripline", "thin strip", "pair"])
def test_half_model_measures_the_full_current(name):
    """With h mirror symmetric as in the even mode, the half model gives the full model's current.

    Even mode: hx is even in x and hy odd, so hy vanishes on the magnetic wall. hx[i] sits on grid
    line i and hy[i] between lines i and i + 1. For a trace cut by the wall, the half loop counts
    half a cell of hx at x = 0 and is doubled, which also tests the half cell there.
    """
    full = build(name, "none")
    half = build(name, "even")
    rng = np.random.default_rng(6)
    hx = rng.standard_normal(full.model.shape)
    hx = (hx + hx[::-1]) / 2
    hy = np.zeros(full.model.shape)
    random_hy = rng.standard_normal(full.model.shape)[:-1]
    hy[:-1] = (random_hy - random_hy[::-1]) / 2
    full_fields = {"Hx": hx, "Hy": hy}
    half_fields = {field: values[half.first_column :] for field, values in full_fields.items()}

    trace = len(full.section.signals) - 1
    line3d.add_current_probe(full, "I", K, trace)
    line3d.add_current_probe(half, "I", K, trace)
    full_current = current_value(full.model, "I", full_fields)
    half_current = current_value(half.model, "I", half_fields)
    assert abs(half_current - full_current) <= 1e-12 * abs(full_current)


def test_probe_records_on_a_solver():
    """A solver records the same sums: I from h before the step's E update, V from E after it.

    With zero E, the h update of the first step changes nothing, so the current is that of the
    random h set at the start. current_record adds the hx and the hy probe.
    """
    line_model = build("stripline", "even")
    line3d.add_voltage_probe(line_model, "V", K)
    line3d.add_current_probe(line_model, "I", K)
    solver = NumpyFdtd(line_model.model)
    rng = np.random.default_rng(7)
    h = {field: rng.standard_normal(line_model.model.shape) for field in ("Hx", "Hy")}
    for field, values in h.items():
        solver.set_field(field, values)
    solver.run(1)
    current = current_value(line_model.model, "I", h)
    assert line3d.current_record(solver, "I")[0] == pytest.approx(current, rel=1e-12)
    voltage = probe_value(line_model.model, "V", {"Ey": solver.field("Ey")})
    assert voltage != 0
    assert solver.probe("V")[0] == pytest.approx(voltage, rel=1e-12)


def test_trace_nodes():
    """Grid lines of the traces, the middle line, and the traces a half model does not hold."""
    line_model = build("pair", "odd")
    x, y = line_model.model.lines[:2]
    nodes = line3d.trace_nodes(line_model, 1)
    assert x[nodes.i0] == pytest.approx(0.1 * MM, abs=1e-12)
    assert x[nodes.i1] == pytest.approx(0.25 * MM, abs=1e-12)
    assert x[nodes.center] == pytest.approx(0.175 * MM, abs=1e-12)
    assert y[nodes.j0] == pytest.approx(0.368 * MM, abs=1e-12)
    assert y[nodes.j1] == pytest.approx(0.403 * MM, abs=1e-12)
    assert not nodes.mirrored
    with pytest.raises(ValueError, match="mirror image"):
        line3d.trace_nodes(line_model, 0)
    single = build("stripline", "even")
    nodes = line3d.trace_nodes(single, 0)
    assert (nodes.i0, nodes.center, nodes.mirrored) == (0, 0, True)


def test_box_cutoff():
    """The estimates of section 2 of the Phase 3 design, on boxes where they are exact or simple."""
    width, height, eps = 4e-3, 1e-3, 4.0
    box = Rect(-width / 2, width / 2, 0.0, height)
    trace = (Rect(-1e-4, 1e-4, 4e-4, 5e-4),)
    filled = (Layer(0.0, height, eps),)
    # A box filled with one dielectric: TE10 across the width.
    closed = CrossSection(box, trace, filled)
    assert line3d.box_cutoff(closed) == pytest.approx(C0 / (2 * width * np.sqrt(eps)))
    # Magnetic top: a quarter wave up the height is lower than half a wave across.
    tall = CrossSection(Rect(-1e-3, 1e-3, 0.0, 3e-3), trace, (), top="open")
    assert line3d.box_cutoff(tall) == pytest.approx(C0 / (4 * 3e-3))
    # Ground at the top as well: half a wave up the height.
    tall_closed = CrossSection(Rect(-1e-3, 1e-3, 0.0, 3e-3), trace, ())
    assert line3d.box_cutoff(tall_closed) == pytest.approx(C0 / (2 * 3e-3))
    # A layer above the box changes nothing.
    above = CrossSection(box, trace, (*filled, Layer(2 * height, 3 * height, 10.0)))
    assert line3d.box_cutoff(above) == pytest.approx(C0 / (2 * width * np.sqrt(eps)))
    # Half the height in the dielectric: 1 / eps_series = (1/2) / 4 + (1/2) / 1.
    layered = CrossSection(box, trace, (Layer(0.0, height / 2, eps),))
    assert line3d.box_cutoff(layered) == pytest.approx(C0 / (2 * width) * np.sqrt(0.625))
    # Two ground planes with magnetic walls between them carry a mode of their own.
    parallel_plates = CrossSection(box, trace, filled, sides="open")
    assert line3d.box_cutoff(parallel_plates) == 0.0


def test_box_modes_limit_the_frequency_of_inhomogeneous_lines():
    """A microstrip raises above 0.8 times the box cutoff; a stripline, one dielectric, does not."""
    section = microstrip(0.15 * MM, 0.092 * MM, 0.070 * MM, 4.2, margin=60)
    limit = line3d.BOX_MODE_MARGIN * line3d.box_cutoff(section)
    assert limit < 20e9
    # Slowly growing cells, so that none is too long at these frequencies.
    kwargs = {"finest": 0.04 * MM, "growth": 1.1}
    line3d.extrude(section, CELLS_Z, f_max=0.99 * limit, **kwargs)
    with pytest.raises(ValueError, match="box modes"):
        line3d.extrude(section, CELLS_Z, f_max=1.01 * limit, **kwargs)

    section, finest = CASES["stripline"]
    assert F_MAX > line3d.BOX_MODE_MARGIN * line3d.box_cutoff(section)
    build("stripline", "none")


def test_cells_must_be_short_against_the_wavelength():
    """The largest cell of the stripline is just below 1/20 of a wavelength at 20 GHz in eps 4.2."""
    line_model = build("stripline", "none")
    model = line_model.model
    largest = max(width.max() for width in model.widths)
    wavelength = C0 / (F_MAX * np.sqrt(4.2))
    assert 0.8 * wavelength / 20 < largest < wavelength / 20
    section, finest = CASES["stripline"]
    f_max = wavelength / 20 / largest * F_MAX
    line3d.extrude(section, CELLS_Z, finest=finest, f_max=0.99 * f_max)
    with pytest.raises(ValueError, match="wavelengths"):
        line3d.extrude(section, CELLS_Z, finest=finest, f_max=1.01 * f_max)
    with pytest.raises(ValueError, match="wavelengths"):
        line3d.extrude(section, CELLS_Z, finest=finest, f_max=F_MAX, dz=0.4 * MM)


@pytest.mark.parametrize("name", ["thin strip", "microstrip"])
def test_cell_size_uses_the_material_of_each_cell(name):
    """On a section with air and a dielectric, the limit is set by each cell's own permittivity.

    The limit is computed here on its own, from the section's layers at the middle of each row of
    cells. In "thin strip" the worst cell is a wide one in the eps_r 10.2 substrate, so a check
    with one permittivity for the whole section would put the limit elsewhere.
    """
    section, finest = CASES[name]
    x, y = line3d.mirrored_grid(section, finest).x, make_grid(section, finest).y
    eps_r = np.array([section.eps_r_at(middle) for middle in (y[:-1] + y[1:]) / 2])
    longest = np.maximum(np.maximum(np.diff(x)[:, None], np.diff(y)[None, :]), line3d.DZ)
    f_limit = C0 / (line3d.CELLS_PER_WAVELENGTH * np.max(longest * np.sqrt(eps_r)[None, :]))
    line3d.extrude(section, CELLS_Z, finest=finest, f_max=0.99 * f_limit)
    with pytest.raises(ValueError, match="wavelengths"):
        line3d.extrude(section, CELLS_Z, finest=finest, f_max=1.01 * f_limit)


def test_invalid_line_models_are_rejected():
    section, finest = CASES["stripline"]
    kwargs = {"finest": finest, "f_max": F_MAX}
    with pytest.raises(ValueError, match="symmetry"):
        line3d.extrude(section, CELLS_Z, symmetry="half", **kwargs)
    with pytest.raises(ValueError, match="electric wall"):
        line3d.extrude(section, CELLS_Z, symmetry="odd", **kwargs)
    shifted = CrossSection(section.box, (Rect(0.0, 0.2 * MM, 0.28 * MM, 0.3 * MM),), ())
    with pytest.raises(ValueError, match="symmetric"):
        line3d.extrude(shifted, CELLS_Z, **kwargs)
    box = section.box
    wider_right = CrossSection(Rect(box.x0, 2 * box.x1, box.y0, box.y1), section.signals, ())
    with pytest.raises(ValueError, match="symmetric"):
        line3d.extrude(wider_right, CELLS_Z, **kwargs)
    upside_down = CrossSection(section.box, section.signals, section.layers, bottom="open")
    with pytest.raises(ValueError, match="ground plane"):
        line3d.extrude(upside_down, CELLS_Z, **kwargs)


# ---- mode source, run control and ports ---------------------------------------------------------


def source_weights(line_model, k):
    """The weights of the sources at plane k as arrays [i, j] for Ex and Ey, zero elsewhere."""
    result = {name: np.zeros(line_model.model.shape[:2]) for name in ("Ex", "Ey")}
    for source in line_model.model.sources:
        points = source.points
        assert np.all(points.k == k)
        result[points.field][points.i, points.j] += points.weights
    return result


def test_mode_source_weights_are_the_air_field_over_the_edge_permittivity():
    """On a microstrip, w = E_air / eps of each edge, which is the mean of the cells around it.

    The permittivities are worked out here from the layers of the section, not from the solver's
    coefficients: 1 in the air, 4.2 in the substrate, and on the surface of the substrate the mean
    of the two, weighted by the heights of the cells below and above. Edges in a conductor get no
    source. weights="field" gives the field with the dielectric, without division.
    """
    section, _ = CASES["microstrip"]
    line_model = build("microstrip", "even")
    line3d.add_mode_source(line_model, K)
    model = line_model.model
    y = model.lines[1]
    dy = model.widths[1]
    eps_cells = np.array([section.eps_r_at(middle) for middle in (y[:-1] + y[1:]) / 2])
    eps_ey = np.append(eps_cells, 1.0)  # an Ey edge lies in one row of cells; the last is unused
    padded_eps, padded_dy = np.pad(eps_cells, 1, mode="edge"), np.pad(dy, 1, mode="edge")
    below, above = slice(0, -1), slice(1, None)
    eps_ex = (padded_eps[below] * padded_dy[below] + padded_eps[above] * padded_dy[above]) / (
        padded_dy[below] + padded_dy[above]
    )
    assert np.any((eps_ex > 1.01) & (eps_ex < 4.19))  # the surface of the substrate is tested

    ex, ey = line3d.static_field(line_model, (1.0,), dielectric=False)
    conducting = {name: cb[:, :, K] == 0 for name, (_, cb) in model.e_coefficients().items()}
    expected = {
        "Ex": np.where(conducting["Ex"], 0.0, ex / eps_ex[None, :]),
        "Ey": np.where(conducting["Ey"], 0.0, ey / eps_ey[None, :]),
    }
    weights = source_weights(line_model, K)
    for name in ("Ex", "Ey"):
        np.testing.assert_allclose(weights[name], expected[name], rtol=1e-12, atol=0)

    field_model = build("microstrip", "even")
    line3d.add_mode_source(field_model, K, weights="field")
    ex, ey = line3d.static_field(field_model, (1.0,), dielectric=True)
    weights = source_weights(field_model, K)
    np.testing.assert_array_equal(weights["Ex"], np.where(conducting["Ex"], 0.0, ex))
    np.testing.assert_array_equal(weights["Ey"], np.where(conducting["Ey"], 0.0, ey))


@pytest.mark.parametrize(
    ("name", "symmetry", "full_voltages"),
    [
        ("stripline", "even", (1.0,)),
        ("thin strip", "even", (1.0,)),
        ("pair", "even", (1.0, 1.0)),
        ("pair", "odd", (1.0, -1.0)),
    ],
)
def test_half_model_source_is_half_of_the_full_one(name, symmetry, full_voltages):
    """The source of a half model equals that of the full model with the mode's voltages, at x >= 0.

    In the odd mode Ey on the electric wall at x = 0 gets no source; in the full model it is zero
    there by symmetry.
    """
    half, full = build(name, symmetry), build(name, "none")
    line3d.add_mode_source(half, K)
    line3d.add_mode_source(full, K, voltages=full_voltages)
    half_weights, full_weights = source_weights(half, K), source_weights(full, K)
    for field in ("Ex", "Ey"):
        expected = full_weights[field][half.first_column :]
        scale = np.max(abs(expected))
        np.testing.assert_allclose(half_weights[field], expected, rtol=1e-9, atol=1e-12 * scale)
    if symmetry == "odd":
        assert np.all(half_weights["Ey"][0] == 0)


def test_mode_source_pulse():
    """One pulse for all points: peak 1, no DC part, and as small at its end as at its start."""
    line_model = build("stripline", "even")
    line3d.add_mode_source(line_model, K)
    waveforms = [source.waveform for source in line_model.model.sources]
    np.testing.assert_array_equal(waveforms[0], waveforms[1])
    pulse = waveforms[0]
    width = 0.58 / line3d.SOURCE_BANDWIDTH
    assert len(pulse) == int(np.ceil(9 * width / line_model.model.dt)) + 1
    assert np.max(abs(pulse)) == pytest.approx(1.0, abs=1e-3)
    assert abs(pulse[0]) < 1e-7 and abs(pulse[-1]) < 1e-7
    assert abs(np.sum(pulse)) < 1e-6 * np.sum(abs(pulse))


def test_invalid_mode_sources_are_rejected():
    line_model = build("stripline", "even")
    for k in (9, CELLS_Z - 10):  # the last cell of the first layer, the first of the second
        with pytest.raises(ValueError, match="absorbing layer"):
            line3d.add_mode_source(line_model, k)
    with pytest.raises(ValueError, match="weights"):
        line3d.add_mode_source(line_model, K, weights="charge")
    with pytest.raises(ValueError, match="voltages"):
        line3d.add_mode_source(build("pair", "none"), K)
    assert line3d.mode_voltages(build("pair", "odd")) == (1.0, -1.0)
    assert line3d.mode_voltages(build("pair", "even")) == (1.0, 1.0)


class RecordedSolver:
    """Stands in for a solver: it plays back given records, one entry per step."""

    def __init__(self, records):
        self.records = records
        self.steps = 0

    def run(self, steps):
        self.steps += steps

    def probe(self, name):
        return self.records[name][: self.steps]


def stand_in_model(records, source_steps=0):
    sources = [SimpleNamespace(waveform=np.zeros(source_steps))] if source_steps else []
    return SimpleNamespace(model=SimpleNamespace(probes=dict.fromkeys(records), sources=sources))


def test_run_until_quiet_waits_for_every_probe():
    """Each probe must fall to 1e-6 of its own peak; one that starts late sets the end.

    "early" decays from step 0 and is quiet in the chunk that starts at 7000 (exp(-14) < 1e-6 <
    exp(-12)). "late" is zero until step 5000 and is quiet in the chunk that starts at 12000.
    """
    n = np.arange(40000)
    records = {
        "early": np.exp(-n / 500),
        "late": np.where(n >= 5000, -3 * np.exp(-(n - 5000) / 500), 0.0),
    }
    assert (
        line3d.run_until_quiet(
            RecordedSolver({"early": records["early"]}),
            stand_in_model({"early": None}),
            cap=40000,
            chunk=1000,
        )
        == 8000
    )
    solver = RecordedSolver(records)
    assert line3d.run_until_quiet(solver, stand_in_model(records), cap=40000, chunk=1000) == 13000


def test_run_until_quiet_waits_for_the_sources():
    """Quiet probes do not end the run while a source is still adding its waveform."""
    records = {"fast": np.exp(-np.arange(40000) / 10.0)}
    line_model = stand_in_model(records, source_steps=5500)
    steps = line3d.run_until_quiet(RecordedSolver(records), line_model, cap=40000, chunk=1000)
    assert steps == 6000


def test_run_until_quiet_waits_for_min_steps():
    """Quiet probes do not end the run before min_steps: a later wave may still come (B-018)."""
    records = {"fast": np.exp(-np.arange(40000) / 10.0)}
    line_model = stand_in_model(records)
    solver = RecordedSolver(records)
    assert (
        line3d.run_until_quiet(solver, line_model, cap=40000, chunk=1000, min_steps=9500) == 10000
    )


def test_run_until_quiet_raises_at_the_cap():
    """A probe that has seen nothing is not quiet, and neither is one that decays too slowly."""
    for record in (np.zeros(10000), np.exp(-np.arange(10000) / 2000)):
        records = {"probe": record}
        with pytest.raises(line3d.NotQuiet, match="not quiet after 7500 steps"):
            line3d.run_until_quiet(
                RecordedSolver(records), stand_in_model(records), cap=7500, chunk=1000
            )


def test_port_planes_and_positions():
    """V at z_k and I half a cell further; no plane may lie in an absorbing layer."""
    line_model = build("stripline", "even")
    port = line3d.add_port(line_model, "p", [10, 12, 13])
    z = line_model.model.lines[2]
    np.testing.assert_array_equal(port.voltage_z, z[[10, 12, 13]])
    np.testing.assert_allclose(port.current_z, z[[10, 12, 13]] + line3d.DZ / 2, rtol=1e-12)
    for p in range(3):
        for suffix in ("", line3d.HX, line3d.HY):
            name = f"p.V{p}" if suffix == "" else f"p.I{p}{suffix}"
            assert name in line_model.model.probes
    with pytest.raises(ValueError, match="absorbing layer"):
        line3d.add_port(line_model, "q", [9, 12])
    with pytest.raises(ValueError, match="absorbing layer"):
        line3d.add_port(line_model, "q", [12, CELLS_Z - 10])


def test_port_spectra_put_v_and_i_at_their_own_times():
    """The same record as V and as I: V belongs to (n + 1) dt and I to (n + 1/2) dt.

    So the spectrum of I is that of V times exp(j omega dt / 2). The current is the sum of its
    hx and hy records.
    """
    line_model = build("stripline", "even")
    port = line3d.add_port(line_model, "p", [11, 13])
    rng = np.random.default_rng(8)
    signal = rng.standard_normal((2, 300))
    part = rng.standard_normal((2, 300))
    records = {}
    for p in range(2):
        records[f"p.V{p}"] = signal[p]
        records[f"p.I{p}{line3d.HX}"] = part[p]
        records[f"p.I{p}{line3d.HY}"] = signal[p] - part[p]
    solver = RecordedSolver(records)
    solver.steps = 300
    frequencies = np.array([1e9, 7e9, 20e9])
    voltage, current = line3d.port_spectra(solver, line_model, port, frequencies)
    dt = line_model.model.dt
    assert voltage.shape == current.shape == (2, 3)
    expected = voltage * np.exp(1j * np.pi * frequencies * dt)
    np.testing.assert_allclose(current, expected, rtol=1e-12)
    t = (np.arange(300) + 1) * dt
    first = np.sum(signal[0] * np.exp(-2j * np.pi * frequencies[1] * t)) * dt
    assert voltage[0, 1] == pytest.approx(first, rel=1e-12)


def test_differential_spectra_take_the_odd_part_of_a_pair():
    """V1 - V2 and (I1 - I2) / 2: an odd part counts once per trace, an even part drops out.

    Trace 1 carries v and i plus a common part, trace 2 -v and -i plus the same common part. The
    result must be the spectra of 2 v and of i, at the times of V and of I.
    """
    line_model = build("pair", "none")
    ports = [line3d.add_port(line_model, f"t{t}", [11, 13], trace=t) for t in (0, 1)]
    rng = np.random.default_rng(9)
    v, i, common = rng.standard_normal((3, 2, 300))
    records = {}
    for name, sign in (("t0", 1.0), ("t1", -1.0)):
        for p in range(2):
            records[f"{name}.V{p}"] = sign * v[p] + common[p]
            records[f"{name}.I{p}{line3d.HX}"] = sign * i[p] + common[p]
            records[f"{name}.I{p}{line3d.HY}"] = np.zeros(300)
    frequencies = np.array([1e9, 7e9, 20e9])
    solver = RecordedSolver(records)
    solver.steps = 300
    voltage, current = line3d.differential_spectra(solver, line_model, ports, frequencies)
    dt = line_model.model.dt
    expected_v = [spectrum(2 * v[p], dt, frequencies, 1.0) for p in range(2)]
    expected_i = [spectrum(i[p], dt, frequencies, 0.5) for p in range(2)]
    np.testing.assert_allclose(voltage, expected_v, rtol=1e-12)
    np.testing.assert_allclose(current, expected_i, rtol=1e-12)

    other = line3d.add_port(line_model, "t2", [10, 12], trace=1)
    with pytest.raises(ValueError, match="same planes"):
        line3d.differential_spectra(RecordedSolver(records), line_model, [ports[0], other], [1e9])


# ---- a line in a region of a larger model (Phase 4) ---------------------------------------------

SLAB = 0.3 * MM  # height of the part of an embedding model beyond the line's plane
PLANES = ("below", "above")


def shifted(section, offset):
    """The section moved up by offset."""

    def move(rect):
        return Rect(rect.x0, rect.x1, rect.y0 + offset, rect.y1 + offset)

    layers = tuple(
        Layer(layer.y0 + offset, layer.y1 + offset, layer.eps_r) for layer in section.layers
    )
    signals = tuple(move(signal) for signal in section.signals)
    return CrossSection(
        move(section.box), signals, layers, section.bottom, section.top, section.sides
    )


def embed(line_model, plane):
    """The line of an extruded model as a region of a larger model, with its plane inside it.

    Beyond the plane lies a slab SLAB thick, in 4 rows, with eps_r 2.5 and a conductor of its own.
    The plane, a conductor across the whole model, separates the slab from the line. For a plane
    "below" the slab is at the bottom and the line's rows lie above it, at heights shifted by SLAB,
    and the section is given in these coordinates. For "above" the line's rows are upside down at
    the bottom, the plane lies above them and the slab on top; the section is given upright, as it
    is. Returns the region's LineModel.
    """
    section, model = line_model.section, line_model.model
    y = line_model.full_grid.y  # from 0, the plane, for every case here
    height = y[-1]
    slab = np.linspace(0.0, SLAB, 5)
    far_side = line3d.SIDE_WALLS[section.top]
    if plane == "below":
        lines = np.concatenate([slab, SLAB + y[1:]])
        plane_row, walls, given = 4, ("pec", far_side), shifted(section, SLAB)

        def place(y0, y1):
            return (y0 + SLAB, y1 + SLAB)

        slab_bottom = 0.0
    else:
        lines = np.concatenate([height - y[::-1], height + slab[1:]])
        plane_row, walls, given = len(y) - 1, (far_side, "pec"), section

        def place(y0, y1):
            return (height - y1, height - y0)

        slab_bottom = height

    x, z = model.lines[0], model.lines[2]
    embedded = FdtdModel(
        x,
        lines,
        z,
        boundaries=(model.boundaries[0], walls, ("cpml", "cpml")),
        pml_cells=model.pml_cells[2],
        cpml_alpha=line3d.LINE_CPML_ALPHA,
    )
    everywhere = (-np.inf, np.inf)
    for layer in section.layers:
        embedded.add_dielectric(everywhere, place(layer.y0, layer.y1), everywhere, layer.eps_r)
    for signal in section.signals:
        if line_model.symmetry == "none" or signal.x1 > 0:
            embedded.add_conductor((signal.x0, signal.x1), place(signal.y0, signal.y1), everywhere)
    embedded.add_conductor(everywhere, place(0.0, 0.0), everywhere)  # the plane
    embedded.add_dielectric(everywhere, (slab_bottom, slab_bottom + SLAB), everywhere, 2.5)
    in_slab = (slab_bottom + SLAB / 4, slab_bottom + SLAB / 2)
    embedded.add_conductor((x[1], x[3]), in_slab, everywhere)
    return line3d.line_region(
        given, embedded, plane_row=plane_row, plane=plane, symmetry=line_model.symmetry, f_max=F_MAX
    )


@pytest.mark.parametrize("plane", PLANES)
@pytest.mark.parametrize(("name", "symmetry"), MODELS)
def test_region_has_the_grid_and_the_traces_of_the_section(name, symmetry, plane):
    """line_region rebuilds the section's grid from the model's lines and finds its traces there.

    x is the same mirrored grid; y the heights of the rows from the plane, which differ from the
    section's own lines only by the rounding of the shift. The traces lie on the model's rows of
    the section's rows, which for a plane above run downward, so their order turns around.
    """
    alone = build(name, symmetry)
    region = embed(alone, plane)
    section, finest = CASES[name]
    np.testing.assert_array_equal(region.full_grid.x, alone.full_grid.x)
    assert region.first_column == alone.first_column
    offset = SLAB if plane == "below" else 0.0
    np.testing.assert_allclose(
        region.full_grid.y, alone.full_grid.y + offset, rtol=0, atol=1e-9 * finest
    )
    rows = region.model_rows()
    y = region.model.lines[1]
    heights = abs(y[rows] - y[region.plane_row])
    np.testing.assert_allclose(heights, alone.full_grid.y, rtol=0, atol=1e-9 * finest)
    if plane == "above":
        assert np.all(np.diff(rows) == -1) and rows[0] == region.plane_row

    for trace in traces_in(alone):
        nodes, expected = line3d.trace_nodes(region, trace), line3d.trace_nodes(alone, trace)
        ends = sorted(rows[[expected.j0, expected.j1]])
        assert (nodes.i0, nodes.i1, nodes.center, nodes.mirrored) == (
            expected.i0,
            expected.i1,
            expected.center,
            expected.mirrored,
        )
        assert (nodes.j0, nodes.j1) == tuple(ends)


@pytest.mark.parametrize("plane", PLANES)
@pytest.mark.parametrize(("name", "symmetry"), MODELS)
@pytest.mark.parametrize("dielectric", [False, True])
def test_region_static_field_is_that_of_the_section(name, symmetry, plane, dielectric):
    """The static field of a region is the section's, in its rows; zero elsewhere; V of a trace.

    For a plane below, Ex and Ey are those of the section alone, shifted. For a plane above they
    are mirrored, and Ey changes sign: the potential is the same at mirrored points, but up and
    down are exchanged. Outside the line's rows, in the plane and the slab with its conductor,
    there is no field. The voltage probe then reads the trace's voltage, also on a line under its
    plane, where its path runs down from the plane.
    """
    alone = build(name, symmetry)
    region = embed(alone, plane)
    trace_voltages = voltages(alone)
    ex_alone, ey_alone = line3d.static_field(alone, trace_voltages, dielectric)
    ex, ey = line3d.static_field(region, trace_voltages, dielectric)
    rows = region.model_rows()
    edges = np.minimum(rows[:-1], rows[1:])  # the model's Ey between two rows of the region
    sign = 1.0 if plane == "below" else -1.0
    scale = max(np.max(abs(ex_alone)), np.max(abs(ey_alone)))
    np.testing.assert_allclose(ex[:, rows], ex_alone, rtol=0, atol=1e-11 * scale)
    np.testing.assert_allclose(ey[:, edges], sign * ey_alone[:, :-1], rtol=0, atol=1e-11 * scale)
    outside_ex, outside_ey = np.ones(ex.shape, bool), np.ones(ey.shape, bool)
    outside_ex[:, rows], outside_ey[:, edges] = False, False
    assert np.all(ex[outside_ex] == 0) and np.all(ey[outside_ey] == 0)

    fields = {"Ey": np.repeat(ey[:, :, None], CELLS_Z + 1, axis=2)}
    for trace in traces_in(alone):
        line3d.add_voltage_probe(region, f"V{trace}", K, trace)
        assert abs(probe_value(region.model, f"V{trace}", fields) - trace_voltages[trace]) < 1e-12
        points = region.model.probes[f"V{trace}"]
        nodes = line3d.trace_nodes(region, trace)
        if plane == "below":
            assert points.j.min() == region.plane_row and points.j.max() == nodes.j0 - 1
        else:
            assert points.j.min() == nodes.j1 and points.j.max() == region.plane_row - 1


@pytest.mark.parametrize("plane", PLANES)
@pytest.mark.parametrize(("name", "symmetry"), [("microstrip", "even"), ("pair", "odd")])
def test_region_runs_like_the_section_alone(name, symmetry, plane):
    """A run of the region, with its mode source and a port, records what the section alone does.

    The plane separates the region from the rest of the model, so the fields in the region are
    those of the section alone, mirrored for a plane above, up to rounding. This checks the source
    from the embedded static field, and V and I of a port, together. Upside down, V is still the
    trace minus the plane, and I still flows toward +z: the loop of the current probe is the same.
    The run lasts as long as the source pulse, past its peak.
    """
    records = []
    for line_model in (build(name, symmetry), embed(build(name, symmetry), plane)):
        line3d.add_mode_source(line_model, K)
        line3d.add_port(line_model, "p", [K - 1, K + 1], trace=traces_in(line_model)[-1])
        solver = NumpyFdtd(line_model.model)
        solver.run(len(line_model.model.sources[0].waveform))
        records.append(
            [solver.probe(f"p.V{p}") for p in (0, 1)]
            + [line3d.current_record(solver, f"p.I{p}") for p in (0, 1)]
        )
    for alone, region in zip(*records, strict=True):
        assert np.max(abs(alone)) > 0
        np.testing.assert_allclose(region, alone, rtol=0, atol=1e-10 * np.max(abs(alone)))


def test_invalid_regions_are_rejected():
    """The section must be upright, fill whole rows, span the model, and match the wall at x = 0."""
    alone = build("microstrip", "even")
    region = embed(alone, "below")
    section, model = region.section, region.model
    kwargs = {"plane_row": region.plane_row, "f_max": F_MAX}
    line3d.line_region(section, model, **kwargs)
    with pytest.raises(ValueError, match="plane must be"):
        line3d.line_region(section, model, plane="beside", **kwargs)
    with pytest.raises(ValueError, match="symmetry must be"):
        line3d.line_region(section, model, symmetry="half", **kwargs)
    with pytest.raises(ValueError, match="pec at x = 0"):
        line3d.line_region(section, model, symmetry="odd", **kwargs)
    upside_down = CrossSection(section.box, section.signals, section.layers, bottom="open")
    with pytest.raises(ValueError, match="upright"):
        line3d.line_region(upside_down, model, **kwargs)
    box = section.box
    narrower = CrossSection(
        Rect(box.x0 / 2, box.x1 / 2, box.y0, box.y1), section.signals, section.layers
    )
    with pytest.raises(ValueError, match="width"):
        line3d.line_region(narrower, model, **kwargs)
    y = model.lines[1]
    between_rows = (y[-1] + y[-2]) / 2
    lower = CrossSection(
        Rect(box.x0, box.x1, box.y0, between_rows), section.signals, section.layers
    )
    with pytest.raises(ValueError, match="far side"):
        line3d.line_region(lower, model, **kwargs)
    with pytest.raises(ValueError, match="far side"):
        line3d.line_region(section, model, plane_row=region.plane_row + 1, f_max=F_MAX)
    for plane_row in (-1, len(y)):
        with pytest.raises(ValueError, match="plane_row must be"):
            line3d.line_region(section, model, plane_row=plane_row, f_max=F_MAX)
