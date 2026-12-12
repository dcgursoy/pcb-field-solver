"""The openEMS cross-check (Phase 3): the case written for openEMS, and the reading of its results.

The tests of the export run everywhere; openEMS is not needed for them. The test that runs openEMS
is skipped unless PCBFIELD_REQUIRE_OPENEMS=1, and then fails if openEMS is missing (the pattern of
the GPU tests, design log D-003); it also needs the compiled module (conftest).
"""

import json
import os

import numpy as np
import pytest

from pcbfield import line3d, line_cases, openems_export
from pcbfield.cross_section import microstrip, stripline
from pcbfield.fdtd_compiled import CompiledFdtd
from pcbfield.fdtd_model import C0
from pcbfield.signals import gaussian_pulse, spectrum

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
