"""The openEMS cross-check: the case written for openEMS, and the reading of its results.

The tests of the export run everywhere; openEMS is not needed for them. The tests that run openEMS
are skipped unless PCBFIELD_REQUIRE_OPENEMS=1, and then fail if openEMS is missing (the pattern of
the GPU tests, design log D-003); they also need the compiled module (conftest).
"""

import json
import os
from functools import cache
from pathlib import Path

import numpy as np
import pytest

from pcbfield import line3d, line_cases, openems_export, via3d
from pcbfield.cross_section import microstrip, stripline
from pcbfield.fdtd_compiled import CompiledFdtd
from pcbfield.fdtd_model import C0
from pcbfield.signals import gaussian_pulse, spectrum
from pcbfield.stackup import load_stackup

MM = 1e-3
FREQUENCIES = np.arange(1, 20.001, 0.25) * 1e9
FINEST = 0.04 * MM
STRIPLINE = stripline(0.2 * MM, 0.6 * MM, 0.035 * MM, 4.2, margin=1)
OPEN_MICROSTRIP = microstrip(0.15 * MM, 0.092 * MM, 0.070 * MM, 4.2, margin=10, walls="open")
SOURCE = line_cases.PML_CELLS + line_cases.GAP_CELLS


def uniform(section, symmetry="even", gap=1 * MM):
    return line_cases.uniform_line_model(
        section, FREQUENCIES, finest=FINEST, symmetry=symmetry, gaps=(gap,)
    )


def stripline_case(symmetry="even"):
    line_model, ports = uniform(STRIPLINE, symmetry)
    case = openems_export.case(
        line_model, ports, FREQUENCIES, sources=(SOURCE,), excite=0, name="test"
    )
    return line_model, ports, case


@pytest.mark.parametrize("symmetry", ["even", "none"])
def test_the_mesh_is_the_full_grid_and_the_lines_along_z(symmetry):
    """openEMS runs the full width, also when our model is the half at x >= 0 (D-026)."""
    line_model, _, case = stripline_case(symmetry)
    assert case["mesh"]["x"] == line_model.full_grid.x.tolist()
    assert case["mesh"]["y"] == line_model.full_grid.y.tolist()
    assert case["mesh"]["z"] == line_model.model.lines[2].tolist()
    x = np.array(case["mesh"]["x"])
    assert np.array_equal(x, -x[::-1])  # exactly mirrored


def test_walls_and_boxes():
    """Walls as in line3d.extrude, and every box through the whole length, absorbing layers too."""
    line_model, _, case = stripline_case()
    assert case["boundaries"] == ["PEC"] * 4 + ["PML_10"] * 2
    z = line_model.model.lines[2]
    for box in [d["box"] for d in case["dielectrics"]] + case["conductors"]:
        assert (box[0][2], box[1][2]) == (z[0], z[-1])
    assert [d["eps_r"] for d in case["dielectrics"]] == [4.2]
    (trace,) = STRIPLINE.signals
    (metal,) = case["conductors"]
    assert metal == [[trace.x0, trace.y0, z[0]], [trace.x1, trace.y1, z[-1]]]

    line_model, ports = uniform(OPEN_MICROSTRIP)
    device = ((-0.2 * MM, 0.2 * MM), (trace.y0, trace.y1), (1 * MM, 2 * MM))
    case = openems_export.case(
        line_model,
        ports,
        FREQUENCIES,
        sources=(SOURCE,),
        excite=0,
        name="open",
        conductors=(device,),
    )
    assert case["boundaries"] == ["PMC", "PMC", "PEC", "PMC", "PML_10", "PML_10"]
    assert case["conductors"][-1] == [[-0.2 * MM, trace.y0, 1 * MM], [0.2 * MM, trace.y1, 2 * MM]]


def test_a_cell_more_beyond_every_magnetic_wall():
    """openEMS's magnetic wall lies half a cell inside its grid (B-021).

    So a case with such walls has our grid and one cell more beyond each of them, as long as its
    neighbour and filled with almost no eps_r and a very large mu_r, and it gives our time step. A
    case with electric walls has our grid alone and leaves the time step to openEMS.
    """
    line_model, ports = uniform(OPEN_MICROSTRIP)
    case = openems_export.case(
        line_model, ports, FREQUENCIES, sources=(SOURCE,), excite=0, name="open"
    )
    x, y = (np.array(case["mesh"][axis]) for axis in "xy")
    assert x[1:-1].tolist() == line_model.full_grid.x.tolist()
    assert y[:-1].tolist() == line_model.full_grid.y.tolist()  # the ground plane is electric
    assert case["mesh"]["z"] == line_model.model.lines[2].tolist()
    np.testing.assert_allclose([x[1] - x[0], y[-1] - y[-2]], [x[2] - x[1], y[-2] - y[-3]])
    walls = [d for d in case["dielectrics"] if "mu_r" in d]
    z = case["mesh"]["z"]
    assert [w["box"] for w in walls] == [
        [[x[0], y[0], z[0]], [x[1], y[-1], z[-1]]],
        [[x[-2], y[0], z[0]], [x[-1], y[-1], z[-1]]],
        [[x[0], y[-2], z[0]], [x[-1], y[-1], z[-1]]],
    ]
    assert all(w["eps_r"] <= 1e-6 and w["mu_r"] >= 1e6 for w in walls)
    assert case["time_step"] == line_model.model.dt

    _, _, closed = stripline_case()
    assert closed["time_step"] is None
    assert not any("mu_r" in d for d in closed["dielectrics"])


def test_probes_take_the_paths_of_line3d():
    """V and I at the planes of the port, on the paths of our own probes over the full width.

    In the full model, the hy of our current probe lie on the columns of the loop's sides, and the
    hx on its rows: the corners of the loop are their cell centres. V runs from the bottom of the
    trace to y = 0 up its middle, at z_k, the path of add_voltage_probe.
    """
    line_model, ports, case = stripline_case("none")
    model = line_model.model
    x, y, z = model.lines
    probes = {p["name"]: p for p in case["probes"]}
    (port,) = ports
    assert len(probes) == 2 * len(port.planes)
    for p, k in enumerate(port.planes):
        voltage = model.probes[f"port0.V{p}"]
        (i,) = set(voltage.i)
        assert probes[f"port0.V{p}"]["start"] == [x[i], y[voltage.j.max() + 1], z[k]]
        assert probes[f"port0.V{p}"]["stop"] == [x[i], 0.0, z[k]]

        hy = model.probes[f"port0.I{p}" + line3d.HY]
        hx = model.probes[f"port0.I{p}" + line3d.HX]
        centres_x = (x[:-1] + x[1:]) / 2
        centres_y = (y[:-1] + y[1:]) / 2
        current = probes[f"port0.I{p}"]
        assert current["start"][:2] == [centres_x[hy.i.min()], centres_y[hx.j.min()]]
        assert current["stop"][:2] == [centres_x[hy.i.max()], centres_y[hx.j.max()]]
        assert current["start"][2] == current["stop"][2] == port.current_z[p]
        assert current["kind"] == "current" and probes[f"port0.V{p}"]["kind"] == "voltage"


def test_native_ports_start_at_their_source_and_point_to_their_planes():
    """openEMS's MSLPort n: from its source plane along the bottom of the trace to its farthest
    plane, measured at its middle plane, referred to a face when one is given."""
    line_model, ports, faces = line_cases.dielectric_section_model(
        STRIPLINE, FREQUENCIES, eps_r=2.2, length=2 * MM, finest=FINEST, excite=1
    )
    z = line_model.model.lines[2]
    sources = (SOURCE, ports[1].planes[-1] + 10)
    case = openems_export.case(
        line_model, ports, FREQUENCIES, sources=sources, excite=1, name="two", faces=faces
    )
    first, second = case["native_ports"]
    (trace,) = STRIPLINE.signals
    assert [first["excite"], second["excite"]] == [False, True]
    assert first["start"] == [trace.x0, trace.y0, z[SOURCE]]
    assert first["stop"] == [trace.x1, 0.0, z[ports[0].planes[-1]]]
    assert second["start"][2] == z[sources[1]] and second["stop"][2] == z[ports[1].planes[0]]
    assert first["meas_plane_shift"] == pytest.approx(z[ports[0].planes[2]] - z[SOURCE])
    assert second["meas_plane_shift"] == pytest.approx(z[sources[1]] - z[ports[1].planes[2]])
    assert first["reference_plane_shift"] == pytest.approx(z[faces[0]] - z[SOURCE])
    assert second["reference_plane_shift"] == pytest.approx(z[sources[1]] - z[faces[1]])
    current = case["probes"][1]  # port0.I0, around the whole trace
    assert (
        first["current_loop"]
        == second["current_loop"]
        == [
            current["start"][:2],
            current["stop"][:2],
        ]
    )


def test_the_case_is_plain_json(tmp_path):
    _, _, case = stripline_case()
    path = tmp_path / "case.json"
    openems_export.write_case(path, case)
    assert json.loads(path.read_text()) == case


def test_the_case_needs_one_trace_and_one_source_per_port():
    pair = stripline(0.15 * MM, 0.771 * MM, 0.035 * MM, 4.2, spacing=0.2 * MM, margin=2)
    line_model, ports = line_cases.pair_mode_model(pair, FREQUENCIES, finest=FINEST, mode="odd")
    with pytest.raises(ValueError, match="single trace"):
        openems_export.case(line_model, ports, FREQUENCIES, sources=(SOURCE,), excite=0, name="p")
    line_model, ports = uniform(STRIPLINE)
    with pytest.raises(ValueError, match="one source plane per port"):
        openems_export.case(line_model, ports, FREQUENCIES, sources=(), excite=0, name="s")


def test_the_pulse_is_gaussian_pulse_as_openems_evaluates_it():
    """The function string, evaluated as openEMS's parser would, gives signals.gaussian_pulse."""
    pulse = openems_export.pulse()
    dt = 1e-13
    t = np.arange(4000) * dt
    expression = pulse["function"].replace("^", "**")
    values = eval(expression, {"exp": np.exp, "t": t})  # a string the module made itself
    expected = gaussian_pulse(dt, len(t), openems_export.OPENEMS_BANDWIDTH)
    np.testing.assert_allclose(values, expected, rtol=0, atol=1e-14)
    assert pulse["nyquist_frequency"] == openems_export.OPENEMS_BANDWIDTH


def write_probe(path, time, value):
    """A record in openEMS's format: comment lines with %, then time and value per line."""
    lines = ["% time-domain voltage integration by openEMS", "% t/s\tvoltage"]
    lines += [f"{t:.12g}\t{v:.12g}" for t, v in zip(time, value, strict=True)]
    path.write_text("\n".join(lines) + "\n")


def test_a_record_is_transformed_at_its_own_instants(tmp_path):
    """A current record starts at dt / 2: its spectrum must be that of signals.spectrum with the
    offset 1/2, the time step that of the file, and samples not one step apart raise."""
    dt = 1.05e-13
    value = gaussian_pulse(dt, 3000, 20e9)
    time = (np.arange(len(value)) + 0.5) * dt
    write_probe(tmp_path / "I", time, value)
    result, step = openems_export.probe_spectrum(tmp_path / "I", FREQUENCIES)
    assert step == pytest.approx(dt, rel=1e-9)
    expected = spectrum(value, dt, FREQUENCIES, offset=0.5)
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-9 * np.max(abs(expected)))

    time[100:] += dt / 2
    write_probe(tmp_path / "bad", time, value)
    with pytest.raises(ValueError, match="one time step apart"):
        openems_export.probe_spectrum(tmp_path / "bad", FREQUENCIES)


def test_fit_records_finds_the_wave_in_the_records(tmp_path):
    """A pulse toward +z at C0 / 2 on a 50 ohm line, written to files as openEMS writes records.

    The fit must give this Zc and beta, and no wave the other way. At 0.25 GHz beta times the
    spacing is 0.03, below the default bound, so fit_records must pass the lower bound on.
    """
    speed, zc, dt = C0 / 2, 50.0, 1e-13
    frequencies = np.array([0.25e9, 1e9, 4e9])
    planes = tuple(range(5))
    voltage_z = 10 * MM + 3 * MM * np.array(planes)
    port = line3d.Port("F", planes, voltage_z, voltage_z + line3d.DZ / 2)
    time_v = np.arange(6000) * dt
    time_i = time_v + dt / 2

    def wave(time, z):
        return np.exp(-(((time - z / speed - 100e-12) / 20e-12) ** 2))

    for p in planes:
        write_probe(tmp_path / f"F.V{p}", time_v, wave(time_v, port.voltage_z[p]))
        write_probe(tmp_path / f"F.I{p}", time_i, wave(time_i, port.current_z[p]) / zc)
    with pytest.raises(ValueError, match="beta times the plane spacing"):
        openems_export.fit_records(tmp_path, port, frequencies)
    fit = openems_export.fit_records(
        tmp_path, port, frequencies, min_beta_spacing=via3d.MIN_BETA_SPACING
    )
    np.testing.assert_allclose(fit.zc, zc, rtol=1e-6)
    np.testing.assert_allclose(fit.gamma, 2j * np.pi * frequencies / speed, rtol=1e-6)
    assert np.max(abs(fit.reflection)) < 1e-6


def test_native_s_takes_column_j_from_the_run_that_excites_port_j(tmp_path):
    """S_ij = reflected_i / incident_j of run j, the way openEMS's examples compute S."""
    rng = np.random.default_rng(1)
    frequencies = [1e9, 2e9]
    runs = []
    for j in range(2):
        ports = []
        for _ in range(2):
            values = rng.normal(size=(4, 2, 2))
            ports.append(
                {
                    key: [values[n, 0].tolist(), values[n, 1].tolist()]
                    for n, key in enumerate(("zc", "beta", "incident", "reflected"))
                }
            )
        folder = tmp_path / f"run{j}"
        folder.mkdir()
        (folder / "native.json").write_text(
            json.dumps({"frequencies": frequencies, "ports": ports})
        )
        runs.append(
            [{k: np.array(v[0]) + 1j * np.array(v[1]) for k, v in p.items()} for p in ports]
        )
    s = openems_export.native_s_parameters([tmp_path / "run0", tmp_path / "run1"])
    assert s.shape == (2, 2, 2)
    for i in range(2):
        for j in range(2):
            np.testing.assert_allclose(
                s[:, i, j], runs[j][i]["reflected"] / runs[j][j]["incident"], rtol=1e-15
            )


# ---- the via (Phase 4, design log D-034) ---------------------------------------------------------

BOARD = Path(__file__).parent.parent / "examples" / "stackups" / "six_layer.yaml"
VIA_BAND = np.arange(16, 81) * 0.25e9  # 4 to 20 GHz, for short ports
VIA_GAP = 3 * MM  # from openEMS's source to the planes of set F, as in analysis/phase4_openems.py
# The small via of test_via3d.py, with this gap.
SMALL_VIA = {
    "finest": 0.08 * MM,
    "return_vias": True,
    "gap": VIA_GAP,
    "near": 1.5 * MM,
    "shift": 0.5 * MM,
    "spacing": 0.5 * MM,
    "air_heights": 5,
    "x_core": 1.5 * MM,
}


@cache
def small_via(excite=1, return_vias=True):
    """(via, ports, case) of the small via; excite 1 puts the source on the L6 line."""
    options = SMALL_VIA | {"return_vias": return_vias}
    via, ports, _ = via3d.via_case_model(
        load_stackup(BOARD), "se50_L1", VIA_BAND, excite=excite, **options
    )
    cells = round(VIA_GAP / line3d.DZ)
    sources = (ports[0].planes[0] - cells, ports[1].planes[-1] + cells)
    # Our own source is at the same plane.
    assert {int(k) for s in via.model.sources for k in s.points.k} == {sources[excite]}
    case = openems_export.via_case(
        via,
        ports,
        VIA_BAND,
        sources=sources,
        excite=excite,
        name="via",
        end_criteria=1e-6,
    )
    return via, ports, case


def inside(points, box):
    """Which points, the product of their x, y and z, lie in the closed box."""
    masks = [(p >= low) & (p <= high) for p, low, high in zip(points, *box, strict=True)]
    return masks[0][:, None, None] & masks[1][None, :, None] & masks[2][None, None, :]


@pytest.mark.parametrize("return_vias", [True, False])
def test_the_via_case_is_our_model_and_its_mirror_image(return_vias):
    """Copper and dielectric of the boxes, sampled as openEMS does, against our half model.

    openEMS makes an edge copper if its middle lies in a conductor. The edges at x >= 0 must be
    those of our model, and the rest their mirror image. The cell centres must have our eps_r.
    """
    via, _, case = small_via(return_vias=return_vias)
    model = via.model
    far, columns = len(model.lines[0]) - 1, len(model.lines[0])
    x = np.array(case["mesh"]["x"])
    assert np.array_equal(x[far:], model.lines[0]) and np.array_equal(x, -x[::-1])
    y, z = model.lines[1:]
    assert case["mesh"]["y"][1:-1] == y.tolist() and case["mesh"]["z"] == z.tolist()
    assert case["boundaries"] == ["PML_10"] * 2 + ["PMC"] * 2 + ["PML_10"] * 2

    lines = (x, y, z)
    centres = [(line[:-1] + line[1:]) / 2 for line in lines]
    for axis, name in enumerate(("Ex", "Ey", "Ez")):
        points = [centres[n] if n == axis else lines[n] for n in range(3)]
        copper = np.zeros([len(p) for p in points], dtype=bool)
        for box in case["conductors"]:
            copper |= inside(points, box)
        expected = model.is_pec[name][tuple(slice(len(p)) for p in (points[0][far:], *points[1:]))]
        assert np.count_nonzero(expected) > 0
        assert np.array_equal(copper[far:], expected)
        assert np.array_equal(copper, copper[::-1])
    eps_r = np.ones([len(c) for c in centres])
    for dielectric in case["dielectrics"]:
        eps_r[inside(centres, dielectric["box"])] = dielectric["eps_r"]
    assert np.array_equal(eps_r[far:], model.eps_r)
    assert np.array_equal(eps_r, eps_r[::-1]) and eps_r.shape[0] == 2 * (columns - 1)


def test_via_probes_take_the_paths_of_line3d_on_both_lines():
    """The probes of all four ports, the L6 line hanging upside down below L5.

    openEMS's voltage is the integral of E from start to stop, so its sign is that of stop - start.
    Ours is the sum of the weights times E: the same path, and the same sign. The right, the lower
    and the upper side of the current loop lie on the hy and hx of ours; the left one is the mirror
    image of the right one.
    """
    via, ports, case = small_via()
    x, y, z = via.model.lines
    centres_x, centres_y = (x[:-1] + x[1:]) / 2, (y[:-1] + y[1:]) / 2
    probes = {p["name"]: p for p in case["probes"]}
    assert [port.name for port in ports] == ["F.top", "F.bottom", "N.top", "N.bottom"]
    assert len(probes) == 2 * sum(len(port.planes) for port in ports)
    for port in ports:
        for p, k in enumerate(port.planes):
            ours = via.model.probes[f"{port.name}.V{p}"]
            start, stop = (probes[f"{port.name}.V{p}"][end] for end in ("start", "stop"))
            assert [start[0], stop[0]] == [0.0, 0.0] and start[2] == stop[2] == z[k]
            assert sorted([start[1], stop[1]]) == [y[ours.j.min()], y[ours.j.max() + 1]]
            assert np.all(np.sign(ours.weights) == np.sign(stop[1] - start[1]))

            hy = via.model.probes[f"{port.name}.I{p}" + line3d.HY]
            hx = via.model.probes[f"{port.name}.I{p}" + line3d.HX]
            low, high = (probes[f"{port.name}.I{p}"][end] for end in ("start", "stop"))
            (right,) = set(hy.i)
            assert [low[0], high[0]] == [-centres_x[right], centres_x[right]]
            assert [low[1], high[1]] == [centres_y[hx.j.min()], centres_y[hx.j.max()]]
            assert low[2] == high[2] == port.current_z[p]


@pytest.mark.parametrize("excite", [0, 1])
def test_via_native_ports(excite):
    """openEMS's two ports: from the copper face toward the plane, to the planes of set F, and
    referred to the via axis. The heights are those of D-032, the middle of the board at 0."""
    _, ports, case = small_via(excite)
    top, bottom = case["native_ports"]
    assert [top["excite"], bottom["excite"]] == [excite == 0, excite == 1]
    half = 0.144 * MM / 2
    # L1's lower face and L2's upper face; L6's upper face and L5's lower face.
    np.testing.assert_allclose(top["start"][:2], [-half, 0.71 * MM], atol=1e-12)
    np.testing.assert_allclose(top["stop"][:2], [half, 0.618 * MM], atol=1e-12)
    np.testing.assert_allclose(bottom["start"][:2], [-half, -0.71 * MM], atol=1e-12)
    np.testing.assert_allclose(bottom["stop"][:2], [half, -0.618 * MM], atol=1e-12)
    for spec, port, side in ((top, ports[0], -1), (bottom, ports[1], 1)):
        # Set F: 2 mm from the axis to 4 mm, its middle at 3 mm; the source at 4 mm + the gap.
        np.testing.assert_allclose(
            side * np.array(sorted(port.voltage_z, key=abs))[[0, -1]], [2 * MM, 4 * MM], atol=1e-12
        )
        np.testing.assert_allclose(
            [side * spec["start"][2], side * spec["stop"][2]], [7 * MM, 2 * MM], atol=1e-12
        )
        assert spec["meas_plane_shift"] == pytest.approx(4 * MM)
        assert spec["reference_plane_shift"] == pytest.approx(7 * MM)


def test_invalid_via_cases_are_rejected():
    via, ports, _ = small_via()
    kwargs = {"sources": (20, 100), "excite": 0, "name": "bad"}
    with pytest.raises(ValueError, match="pairs of ports"):
        openems_export.via_case(via, ports[:1], VIA_BAND, **kwargs)
    with pytest.raises(ValueError, match="two source planes"):
        openems_export.via_case(via, ports, VIA_BAND, **(kwargs | {"sources": (20,)}))
    mesh = [np.arange(4.0)] * 3
    with pytest.raises(ValueError, match="no grid line at 1.5"):
        openems_export._box_on_lines(mesh, (0, 1.5), (0, 1), (0, 1))


# ---- with openEMS ------------------------------------------------------------------------------


@pytest.fixture
def openems():
    if os.environ.get("PCBFIELD_REQUIRE_OPENEMS") != "1":
        pytest.skip("runs openEMS only with PCBFIELD_REQUIRE_OPENEMS=1")
    if not openems_export.openems_available():
        pytest.fail(f"openEMS is missing: {openems_export.OPENEMS_PYTHON}")


def test_openems_gives_our_stripline(openems, cuda_module, tmp_path):
    """Small T13, T13p and T14 on a stripline with cells of 0.04 mm (design log, D-026).

    openEMS runs the full width with its own port; we run the half model with the mode source.
    The planes are 12 mm from the source, where the near field of openEMS's port has died out.
    Strict: our fit on openEMS's records must give our Zc and eps_eff within the limits of T13
    (1e-3, 5e-4) and a real Zc (T13p, 1e-3), on the mesh openEMS was set up with (D-026).
    Native: openEMS's own port evaluation within those of T14 (1e-2, 5e-3).
    """
    line_model, ports = uniform(STRIPLINE, gap=line_cases.REFERENCE_GAP)
    case = openems_export.case(
        line_model, ports, FREQUENCIES, sources=(SOURCE,), excite=0, name="small"
    )
    openems_export.write_case(tmp_path / "case.json", case)
    openems_export.run_case(tmp_path / "case.json", tmp_path / "out")
    mesh = openems_export.read_json(tmp_path / "out" / "mesh.json")
    assert all(mesh[axis] == case["mesh"][axis] for axis in "xyz")

    solver = CompiledFdtd(line_model.model, "cpu", np.float64)
    line3d.run_until_quiet(solver, line_model, cap=40000)
    ours = line_cases.fit_line(solver, line_model, ports[0], FREQUENCIES)
    strict = openems_export.fit_records(tmp_path / "out" / "sim", ports[0], FREQUENCIES)
    assert np.max(abs(strict.zc / ours.zc - 1)) <= 1e-3
    assert np.max(abs(strict.eps_eff_corrected / ours.eps_eff_corrected - 1)) <= 5e-4
    assert np.max(abs(strict.zc.imag / strict.zc.real)) <= 1e-3

    _, (native,) = openems_export.native_results(tmp_path / "out")
    eps = (C0 * native["beta"].real / (2 * np.pi * FREQUENCIES)) ** 2
    assert np.max(abs(native["zc"] / ours.zc - 1)) <= 1e-2
    assert np.max(abs(eps / ours.eps_eff_corrected - 1)) <= 5e-3


def test_openems_gives_our_via(openems, cuda_module, tmp_path):
    """Small T29: the via with return vias, cells of 0.08 mm, 4 to 20 GHz, the source on L6.

    One run in each solver; the L6 line is the one upside down, whose MSLPort openEMS has to drive
    from below. With the other line almost matched, the waves out of both ports over the wave into
    port 2 are close to a column of S. Both solvers have the same absorbing cells, so these ratios
    are compared directly. The limit is ten times below the 5e-3 of T29: with openEMS's
    magnetic walls half a cell inside ours (B-021) S differed by 4.0e-3, which T29 would pass.
    """
    via, ports, case = small_via(excite=1)
    openems_export.write_case(tmp_path / "case.json", case)
    openems_export.run_case(tmp_path / "case.json", tmp_path / "out")
    mesh = openems_export.read_json(tmp_path / "out" / "mesh.json")
    assert all(mesh[axis] == case["mesh"][axis] for axis in "xyz")
    run = openems_export.read_json(tmp_path / "out" / "run.json")
    assert run["dt"] == pytest.approx(via.model.dt, rel=1e-6)

    solver = CompiledFdtd(via.model, "cpu", np.float64)
    line3d.run_until_quiet(
        solver, via.top, cap=40000, quiet=1e-4, min_steps=line_cases.echo_steps(via.top)
    )
    fit = {"min_beta_spacing": via3d.MIN_BETA_SPACING}
    faces = (via.axis, via.axis)
    ours = line_cases.two_port_fits(solver, via.top, ports, faces, VIA_BAND, **fit)
    theirs = [
        openems_export.fit_records(
            tmp_path / "out" / "sim", port, VIA_BAND, reference_z=0.0, direction=d, **fit
        )
        for port, d in zip(ports, 2 * line_cases.DIRECTIONS, strict=True)
    ]
    for mine, other in zip(ours, theirs, strict=True):
        assert np.max(abs(other.zc / mine.zc - 1)) <= 5e-4

    def column(fits):  # set F
        return np.array([fits[0].scattered, fits[1].scattered]) / fits[1].incident

    assert np.min(abs(column(ours)[0])) > 0.85  # most of the wave gets through
    assert np.max(abs(column(theirs) - column(ours))) <= 5e-4
