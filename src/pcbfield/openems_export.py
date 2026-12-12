"""The cross-check with openEMS (Phase 3): a line model written as an openEMS case, and its records.

openEMS v0.37.0 is an independent FDTD solver, built outside the project (design log, D-012). The
project does not import it. write_case writes a case as JSON; crosscheck/openems_line.py, run by
run_case with the Python of openEMS's own environment, turns it into an openEMS simulation, runs it
and writes the probe records and openEMS's own port results to a folder, which this module reads
(design log, D-026).

A case holds, with all lengths in m:

- the mesh: the full grid of the line model across the line, both halves, and its lines along z.
  openEMS puts E on the edges of this grid and H on the grid through the cell centres, as the
  solvers here do, so both solve the same grid. The mesh is used as it is, not smoothed;
- the walls: "PEC" or "PMC" across the line, as in line3d.extrude, and absorbing layers of the
  same number of cells at both ends of z;
- boxes of dielectric and of conductor: the layers and traces of the section through the whole
  length, absorbing layers included, and any device;
- probes at the planes of the ports, named like those of line3d: V from the bottom of the trace to
  the ground plane at y = 0, up the middle of the trace, at z_k; I around the trace at
  z_(k + 1/2), with corners on cell centres half a cell outside it. openEMS snaps a voltage
  probe to the grid and a current probe to the cell centres, so with corners exactly there the
  probes are the paths of line3d.add_voltage_probe and add_current_probe, over the full width;
- openEMS's own ports (its MSLPort), one per port: openEMS excites the line with them and
  evaluates them itself, which is the independent evaluation of the cross-check.
"""

import json
import os
import subprocess
from pathlib import Path

import numpy as np

from pcbfield import line3d
from pcbfield.signals import spectrum
from pcbfield.transmission import fit_port

SCHEMA = 1
WALLS = {"pec": "PEC", "pmc": "PMC"}
PRIORITY_DIELECTRIC = 10
PRIORITY_CONDUCTOR = 100
# Bandwidth of the pulse in openEMS (signals.gaussian_pulse), lower than the 30 GHz of
# line3d.SOURCE_BANDWIDTH. openEMS's port excites the line in the gap under the trace only, which
# also excites modes of the box. A mode near its cutoff does not travel and rings on long after the
# pulse (seen in a scratch run with 30 GHz, design log D-026). With 20 GHz the pulse has far less
# energy at the cutoffs of the boxes here, which lie above the band.
OPENEMS_BANDWIDTH = 20e9
# openEMS stops when its estimate of the energy in the grid has fallen to this fraction of its
# peak. The plan's 1e-6 is tightened to 1e-8 so that the records end near the noise of single
# precision; analysis/phase3_openems.py checks that they do (design log, D-026).
END_CRITERIA = 1e-8
MAX_STEPS = 400000  # openEMS stops here without an error; the runner then raises

OPENEMS_PYTHON = Path(
    os.environ.get(
        "PCBFIELD_OPENEMS_PYTHON", Path.home() / "opt" / "openEMS" / "venv" / "bin" / "python"
    )
)
RUNNER = Path(__file__).resolve().parents[2] / "crosscheck" / "openems_line.py"


def openems_available():
    """True if the Python of openEMS's environment and the runner are there."""
    return OPENEMS_PYTHON.exists() and RUNNER.exists()


def full_trace_nodes(line_model, trace=0):
    """Grid lines of the full grid on which a trace lies: (i0, i1, j0, j1, center)."""
    signal = line_model.section.signals[trace]
    x, y = line_model.full_grid.x, line_model.full_grid.y
    tolerance = 1e-4 * min(np.diff(x).min(), np.diff(y).min())

    def line(values, value):
        (index,) = np.flatnonzero(abs(values - value) <= tolerance)
        return int(index)

    return (
        line(x, signal.x0),
        line(x, signal.x1),
        line(y, signal.y0),
        line(y, signal.y1),
        line(x, (signal.x0 + signal.x1) / 2),
    )


def current_loop(line_model, trace=0):
    """Corners (x, y) of the current loop around a trace: cell centres half a cell outside it."""
    x, y = line_model.full_grid.x, line_model.full_grid.y
    i0, i1, j0, j1, _ = full_trace_nodes(line_model, trace)
    low = ((x[i0 - 1] + x[i0]) / 2, (y[j0 - 1] + y[j0]) / 2)
    high = ((x[i1] + x[i1 + 1]) / 2, (y[j1] + y[j1 + 1]) / 2)
    return [list(map(float, low)), list(map(float, high))]


def case(
    line_model,
    ports,
    frequencies,
    *,
    sources,
    excite,
    name,
    conductors=(),
    faces=None,
    end_criteria=END_CRITERIA,
    max_steps=MAX_STEPS,
):
    """The openEMS case of a line model with a single trace, as plain data for JSON.

    ports are those of the model (line3d.add_port). sources[n] is the plane k of the source of port
    n; openEMS's port n starts there and points toward the planes of port n, and only port `excite`
    excites the line. faces[n] is the plane k of the reference plane of port n, the face of a
    device, to which openEMS refers its own results; without faces they stay at its measurement
    plane, the middle plane of the port. conductors are devices: boxes ((x0, x1), (y0, y1),
    (z0, z1)) that conduct.
    """
    model = line_model.model
    section = line_model.section
    if len(section.signals) != 1:
        raise ValueError("the openEMS case needs a line with a single trace")
    if model.boundaries[2] != ("cpml", "cpml"):
        raise ValueError("the line must have absorbing layers at both ends of z")
    if len(sources) != len(ports) or not 0 <= excite < len(ports):
        raise ValueError("give one source plane per port, and excite one of the ports")
    faces = (None,) * len(ports) if faces is None else faces

    x, y, z = line_model.full_grid.x, line_model.full_grid.y, model.lines[2]
    everywhere_x, everywhere_z = (float(x[0]), float(x[-1])), (float(z[0]), float(z[-1]))
    dielectrics = [
        {"box": _box(everywhere_x, (layer.y0, layer.y1), everywhere_z), "eps_r": layer.eps_r}
        for layer in section.layers
    ]
    metal = [_box((s.x0, s.x1), (s.y0, s.y1), everywhere_z) for s in section.signals]
    metal += [_box(*device) for device in conductors]

    i0, i1, j0, _, center = full_trace_nodes(line_model)
    loop = current_loop(line_model)
    probes = []
    for port in ports:
        for p, (z_v, z_i) in enumerate(zip(port.voltage_z, port.current_z, strict=True)):
            probes.append(
                {
                    "name": f"{port.name}.V{p}",
                    "kind": "voltage",
                    "start": [float(x[center]), float(y[j0]), float(z_v)],
                    "stop": [float(x[center]), 0.0, float(z_v)],
                }
            )
            probes.append(
                {
                    "name": f"{port.name}.I{p}",
                    "kind": "current",
                    "start": [*loop[0], float(z_i)],
                    "stop": [*loop[1], float(z_i)],
                }
            )

    native = []
    for n, (port, source, face) in enumerate(zip(ports, sources, faces, strict=True)):
        toward = 1 if port.planes[0] > source else -1
        farthest = port.planes[-1] if toward == 1 else port.planes[0]
        middle = port.planes[len(port.planes) // 2]
        native.append(
            {
                "number": n,
                "excite": n == excite,
                "start": [float(x[i0]), float(y[j0]), float(z[source])],
                "stop": [float(x[i1]), 0.0, float(z[farthest])],
                "meas_plane_shift": float(abs(z[middle] - z[source])),
                "reference_plane_shift": None if face is None else float(abs(z[face] - z[source])),
                "current_loop": loop,
            }
        )

    walls = [
        WALLS[line3d.SIDE_WALLS[section.sides]],
        WALLS[line3d.SIDE_WALLS[section.sides]],
        WALLS[line3d.SIDE_WALLS[section.bottom]],
        WALLS[line3d.SIDE_WALLS[section.top]],
    ]
    absorbing = f"PML_{model.pml_cells[2]}"
    return {
        "schema": SCHEMA,
        "name": name,
        "mesh": {"x": x.tolist(), "y": y.tolist(), "z": z.tolist()},
        "boundaries": walls + [absorbing, absorbing],
        "dielectrics": dielectrics,
        "conductors": metal,
        "probes": probes,
        "native_ports": native,
        "frequencies": [float(f) for f in frequencies],
        "excitation": pulse(),
        "end_criteria": end_criteria,
        "max_steps": max_steps,
        "priorities": {"dielectric": PRIORITY_DIELECTRIC, "conductor": PRIORITY_CONDUCTOR},
    }


def pulse(bandwidth=OPENEMS_BANDWIDTH):
    """The pulse of signals.gaussian_pulse as a function of t, for openEMS's custom excitation.

    A differentiated Gaussian, like the pulse of line3d.add_mode_source: it has no DC part, so it
    leaves no charge on the line. openEMS's own Gaussian pulse has one, and in a scratch run the
    records did not become quiet. openEMS samples the function at its own time
    steps and takes the interval of its own port probes and of its end criterion from
    nyquist_frequency.
    """
    width = 0.58 / bandwidth
    delay = 4.5 * width
    scale = np.sqrt(2 * np.e)
    shifted = f"(t-{delay:.17g})/{width:.17g}"
    function = f"-{scale:.17g}*{shifted}*exp(-({shifted})^2)"
    return {"function": function, "nyquist_frequency": float(bandwidth)}


def _box(x, y, z):
    return [[float(x[0]), float(y[0]), float(z[0])], [float(x[1]), float(y[1]), float(z[1])]]


def write_case(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1))


def run_case(case_path, out_dir, threads=0):
    """Run the case in openEMS with crosscheck/openems_line.py; raises if the run fails."""
    if not openems_available():
        raise FileNotFoundError(f"openEMS's Python {OPENEMS_PYTHON} or {RUNNER} is missing")
    command = [str(OPENEMS_PYTHON), str(RUNNER), str(case_path), str(out_dir), str(threads)]
    subprocess.run(command, check=True)


# ---- reading the results ---------------------------------------------------------------------


def read_probe(path):
    """(time, value) of an openEMS probe file: lines of "time value" after comments with %."""
    data = np.loadtxt(path, comments="%", ndmin=2)
    return data[:, 0], data[:, 1]


def probe_spectrum(path, frequencies):
    """Spectrum of a probe record at its own instants, and openEMS's time step: (spectrum, dt).

    openEMS writes each sample with its time: n dt for a voltage, (n + 1/2) dt for a current. The
    transform uses these times, so V and I spectra belong to the same instants
    (signals.spectrum). The probes of a case record every step; anything else raises.
    """
    time, value = read_probe(path)
    dt = (time[-1] - time[0]) / (len(time) - 1)
    if not np.allclose(np.diff(time), dt, rtol=1e-6, atol=0):
        raise ValueError(f"{path}: the samples are not one time step apart")
    return spectrum(value, dt, frequencies, offset=time[0] / dt), dt


def port_spectra(sim_dir, port, frequencies):
    """V and I spectra of a port from openEMS's records, rows = planes, and openEMS's dt."""
    voltage, current, steps = [], [], []
    for p in range(len(port.planes)):
        v, dt_v = probe_spectrum(Path(sim_dir) / f"{port.name}.V{p}", frequencies)
        i, dt_i = probe_spectrum(Path(sim_dir) / f"{port.name}.I{p}", frequencies)
        voltage.append(v)
        current.append(i)
        steps += [dt_v, dt_i]
    if not np.allclose(steps, steps[0], rtol=1e-9, atol=0):
        raise ValueError("the probes of a port have different time steps")
    return np.array(voltage), np.array(current), steps[0]


def fit_records(sim_dir, port, frequencies, *, reference_z=None, direction=1):
    """transmission.fit_port on openEMS's records of a port, with openEMS's own time step.

    The same fit as line_cases.fit_line on the records of the solvers here: the strict
    evaluation of the cross-check (design log, D-026).
    """
    voltage, current, dt = port_spectra(sim_dir, port, frequencies)
    return fit_port(
        frequencies,
        voltage,
        port.voltage_z,
        current,
        port.current_z,
        reference_z=port.voltage_z[0] if reference_z is None else reference_z,
        direction=direction,
        dz=line3d.DZ,
        dt=dt,
    )


def read_json(path):
    return json.loads(Path(path).read_text())


def native_results(out_dir):
    """openEMS's own results per port, at its reference plane: arrays in a dict per port.

    zc and beta are those of openEMS's MSLPort; incident and reflected are the voltages of the
    wave toward the device and of the wave away from it.
    """
    data = read_json(Path(out_dir) / "native.json")
    ports = []
    for port in data["ports"]:
        ports.append(
            {key: np.array(value[0]) + 1j * np.array(value[1]) for key, value in port.items()}
        )
    return np.array(data["frequencies"]), ports


def native_s_parameters(out_dirs):
    """S from openEMS's own port results, out_dirs[j] being the run that excites port j.

    As openEMS computes it: S_ij is the wave away from the device at port i over the wave toward
    it at port j, in the run that excites port j. Unlike transmission.s_from_runs this assumes
    that nothing comes back to the other ports, which holds up to the reflection of the
    absorbing layers.
    """
    runs = [native_results(out_dir)[1] for out_dir in out_dirs]
    count = len(runs)
    columns = []
    for j, ports in enumerate(runs):
        columns.append([ports[i]["reflected"] / ports[j]["incident"] for i in range(count)])
    return np.moveaxis(np.array(columns), -1, 0).transpose(0, 2, 1)
