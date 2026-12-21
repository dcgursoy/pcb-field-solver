"""The cross-check with openEMS: a line or a via model written as an openEMS case, and its records.

openEMS v0.37.0 is an independent FDTD solver, built outside the project (design log, D-012). The
project does not import it. write_case writes a case as JSON; crosscheck/openems_line.py, run by
run_case with the Python of openEMS's own environment, turns it into an openEMS simulation, runs it
and writes the probe records and openEMS's own port results to a folder, which this module reads
(design log, D-026 for the lines of Phase 3, D-034 for the via of Phase 4).

A case holds, with all lengths in m:

- the mesh: the full grid of the model across x, both halves, and its lines along y and z.
  openEMS puts E on the edges of this grid and H on the grid through the cell centres, as the
  solvers here do, so both solve the same grid. The mesh is used as it is, not smoothed;
- the walls: "PEC" or "PMC" across the line, as in line3d.extrude, and absorbing layers of the
  same number of cells at both ends of z. A via model has absorbing layers at both ends of x too.
  openEMS's magnetic wall lies half a cell inside its grid, so a case has one more cell beyond every
  magnetic wall of ours, and then runs with our time step (_add_magnetic_walls, _case);
- boxes of dielectric and of conductor: the layers and traces of the section through the whole
  length, absorbing layers included, and any device. For a via (via_case) the boxes of
  via3d.copper_boxes and their mirror images;
- probes at the planes of the ports, named like those of line3d: V from the trace to its reference
  plane, along the middle of the trace, at z_k; I around the trace at z_(k + 1/2), with corners on
  cell centres half a cell outside it. openEMS snaps a voltage probe to the grid and a current
  probe to the cell centres, so with corners exactly there the probes are the paths of
  line3d.add_voltage_probe and add_current_probe, over the full width;
- openEMS's own ports (its MSLPort), one per port: openEMS excites the line with them and
  evaluates them itself, which is the independent evaluation of the cross-check.
"""

import json
import os
import subprocess
from pathlib import Path

import numpy as np

from pcbfield import line3d, via3d
from pcbfield.signals import spectrum
from pcbfield.transmission import MIN_BETA_SPACING, fit_port

SCHEMA = 2
WALLS = {"pec": "PEC", "pmc": "PMC"}
PRIORITY_DIELECTRIC = 10
PRIORITY_CONDUCTOR = 100
# eps_r and mu_r of the cells beyond a magnetic wall (_add_magnetic_walls). Zero and infinity would
# be exact.
WALL_EPS, WALL_MU = 1e-6, 1e6
# Bandwidth of the pulse in openEMS (signals.gaussian_pulse), lower than the 30 GHz of
# line3d.SOURCE_BANDWIDTH. openEMS's port excites the line in the gap under the trace only, which
# also excites modes of the box. A mode near its cutoff does not travel and rings on long after the
# pulse (seen in a scratch run with 30 GHz, design log D-026). With 20 GHz the pulse has far less
# energy at the cutoffs of the boxes here, which lie above the band.
OPENEMS_BANDWIDTH = 20e9
# openEMS stops when its estimate of the energy in the grid has fallen to this fraction of its
# peak, 1e-8 rather than the 1e-6 first planned, so that the records end near the noise of single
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
    """Grid lines on which a trace lies, (i0, i1, j0, j1, center): columns of the full grid, rows of
    the model (line3d.LineModel.model_rows), so j0 < j1 also for a line upside down."""
    signal = line_model.section.signals[trace]
    x, y = line_model.full_grid.x, line_model.full_grid.y
    tolerance = 1e-4 * min(np.diff(x).min(), np.diff(y).min())

    def line(values, value):
        (index,) = np.flatnonzero(abs(values - value) <= tolerance)
        return int(index)

    rows = line_model.model_rows()
    j0, j1 = sorted(int(rows[line(y, edge)]) for edge in (signal.y0, signal.y1))
    return (
        line(x, signal.x0),
        line(x, signal.x1),
        j0,
        j1,
        line(x, (signal.x0 + signal.x1) / 2),
    )


def current_loop(line_model, trace=0):
    """Corners (x, y) of the current loop around a trace: cell centres half a cell outside it."""
    x, y = line_model.full_grid.x, line_model.model.lines[1]
    i0, i1, j0, j1, _ = full_trace_nodes(line_model, trace)
    low = ((x[i0 - 1] + x[i0]) / 2, (y[j0 - 1] + y[j0]) / 2)
    high = ((x[i1] + x[i1 + 1]) / 2, (y[j1] + y[j1 + 1]) / 2)
    return [list(map(float, low)), list(map(float, high))]


def _trace_and_plane(line_model):
    """Heights of the side of the trace that faces its plane, and of the plane's surface."""
    y = line_model.model.lines[1]
    _, _, j0, j1, _ = full_trace_nodes(line_model)
    facing = j0 if line_model.plane == "below" else j1
    return float(y[facing]), float(y[line_model.plane_row])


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

    walls = [
        WALLS[line3d.SIDE_WALLS[section.sides]],
        WALLS[line3d.SIDE_WALLS[section.sides]],
        WALLS[line3d.SIDE_WALLS[section.bottom]],
        WALLS[line3d.SIDE_WALLS[section.top]],
    ]
    absorbing = f"PML_{model.pml_cells[2]}"
    return _case(
        name,
        mesh=(x, y, z),
        boundaries=walls + [absorbing, absorbing],
        dielectrics=dielectrics,
        conductors=metal,
        probes=[probe for port in ports for probe in _probes(line_model, port)],
        native_ports=[
            _native_port(n, line_model, port, source, face, n == excite)
            for n, (port, source, face) in enumerate(zip(ports, sources, faces, strict=True))
        ],
        time_step=model.dt,
        frequencies=frequencies,
        end_criteria=end_criteria,
        max_steps=max_steps,
    )


def via_case(
    via,
    ports,
    frequencies,
    *,
    sources,
    excite,
    name,
    end_criteria=END_CRITERIA,
    max_steps=MAX_STEPS,
):
    """The openEMS case of a via model (via3d.via_case_model), over the full width of the board.

    ports come in pairs (top, bottom), as via_case_model gives them. All get our probes; openEMS's
    own two ports start at the planes k in `sources` (top, bottom) and point to the planes of the
    first pair, and it refers their results to the via axis. Port `excite` excites its line.

    Our model is the half at x >= 0. Here the copper is the boxes of that half and their mirror
    images, and the absorbing layer of x stands at both ends. The faces of every box are put exactly
    on the grid lines, so that rounding cannot decide whether openEMS takes an edge on a face for
    copper.
    """
    if len(ports) < 2 or len(ports) % 2 or len(sources) != 2 or excite not in (0, 1):
        raise ValueError("give pairs of ports, two source planes, and excite 0 or 1")
    model = via.model
    mesh = (via.top.full_grid.x, *model.lines[1:])
    everywhere = (-np.inf, np.inf)
    dielectrics = [
        {"box": _box_on_lines(mesh, everywhere, heights, everywhere), "eps_r": eps_r}
        for heights, eps_r in via3d.dielectric_slabs(via.layers)
    ]
    (trace,) = via.top.section.signals
    metal = []
    for x, y, z in via3d.copper_boxes(via.layers, trace.x1 - trace.x0, via.return_vias):
        metal += [_box_on_lines(mesh, side, y, z) for side in _both_sides(x)]

    walls = [f"PML_{model.pml_cells[0]}"] * 2  # the far end of x, and its mirror image
    for axis in (1, 2):
        for wall in model.boundaries[axis]:
            walls.append(f"PML_{model.pml_cells[axis]}" if wall == "cpml" else WALLS[wall])
    lines = (via.top, via.bottom)
    return _case(
        name,
        mesh=mesh,
        boundaries=walls,
        dielectrics=dielectrics,
        conductors=metal,
        probes=[p for n, port in enumerate(ports) for p in _probes(lines[n % 2], port)],
        native_ports=[
            _native_port(n, lines[n], ports[n], sources[n], via.axis, n == excite) for n in (0, 1)
        ],
        time_step=model.dt,
        frequencies=frequencies,
        end_criteria=end_criteria,
        max_steps=max_steps,
    )


def _case(name, *, mesh, boundaries, dielectrics, time_step, frequencies, **parts):
    """The dictionary of a case, with what is the same in all of them.

    openEMS chooses its own time step, unless the case has magnetic walls: its estimate of the
    largest stable step takes the filling of the cells beyond them for a tiny one, although no field
    enters these cells. Such a case is run with our time step, which is stable on the same grid.
    """
    mesh, wall_cells = _add_magnetic_walls(mesh, boundaries)
    return {
        "schema": SCHEMA,
        "name": name,
        "mesh": {axis: lines.tolist() for axis, lines in zip("xyz", mesh, strict=True)},
        "boundaries": boundaries,
        "dielectrics": dielectrics + wall_cells,
        "time_step": time_step if wall_cells else None,
        "frequencies": [float(f) for f in frequencies],
        "excitation": pulse(),
        "priorities": {"dielectric": PRIORITY_DIELECTRIC, "conductor": PRIORITY_CONDUCTOR},
        **parts,
    }


def _add_magnetic_walls(mesh, boundaries):
    """The mesh with one more cell beyond every magnetic wall, and the filling of these cells.

    openEMS's "PMC" sets the tangential H of the outermost cells to zero, half a cell inside the
    last grid line (Operator::ApplyMagneticBC in its source). Our wall is the last line itself
    (design log, B-021). So openEMS gets one cell more, and its H = 0 lies beyond our wall. An edge
    on our wall has only half a cell around it in our solver; in openEMS it also has half of the
    new cell. With eps_r near zero and mu_r very large, that half adds neither displacement current
    nor magnetic voltage, so openEMS solves our equations at the wall.
    """
    lines = [np.asarray(axis) for axis in mesh]
    cells = []  # (axis, low, high) of each new cell
    for axis in range(3):
        first, last = boundaries[2 * axis : 2 * axis + 2]
        if first == "PMC":
            beyond = 2 * lines[axis][0] - lines[axis][1]
            cells.append((axis, beyond, lines[axis][0]))
            lines[axis] = np.concatenate([[beyond], lines[axis]])
        if last == "PMC":
            beyond = 2 * lines[axis][-1] - lines[axis][-2]
            cells.append((axis, lines[axis][-1], beyond))
            lines[axis] = np.concatenate([lines[axis], [beyond]])
    filling = []
    for axis, low, high in cells:
        ranges = [(line[0], line[-1]) for line in lines]
        ranges[axis] = (low, high)
        filling.append({"box": _box(*ranges), "eps_r": WALL_EPS, "mu_r": WALL_MU})
    return lines, filling


def _probes(line_model, port):
    """The probes of V and I at every plane of a port, over the full width.

    V runs from the trace to its plane, so that openEMS's integral of E along the path is the
    potential of the trace minus that of the plane, also for a line upside down.
    """
    x = line_model.full_grid.x
    *_, center = full_trace_nodes(line_model)
    trace, plane = _trace_and_plane(line_model)
    low, high = current_loop(line_model)
    probes = []
    for p, (z_v, z_i) in enumerate(zip(port.voltage_z, port.current_z, strict=True)):
        probes.append(
            {
                "name": f"{port.name}.V{p}",
                "kind": "voltage",
                "start": [float(x[center]), trace, float(z_v)],
                "stop": [float(x[center]), plane, float(z_v)],
            }
        )
        probes.append(
            {
                "name": f"{port.name}.I{p}",
                "kind": "current",
                "start": [*low, float(z_i)],
                "stop": [*high, float(z_i)],
            }
        )
    return probes


def _native_port(number, line_model, port, source, face, excite):
    """openEMS's MSLPort from the plane k = source along the trace to the planes of a port.

    It runs from the side of the trace that faces the plane to the plane. openEMS takes from this
    whether the trace lies above its plane or below it.
    """
    x, z = line_model.full_grid.x, line_model.model.lines[2]
    i0, i1, *_ = full_trace_nodes(line_model)
    trace, plane = _trace_and_plane(line_model)
    toward = 1 if port.planes[0] > source else -1
    farthest = port.planes[-1] if toward == 1 else port.planes[0]
    middle = port.planes[len(port.planes) // 2]
    return {
        "number": number,
        "excite": excite,
        "start": [float(x[i0]), trace, float(z[source])],
        "stop": [float(x[i1]), plane, float(z[farthest])],
        "meas_plane_shift": float(abs(z[middle] - z[source])),
        "reference_plane_shift": None if face is None else float(abs(z[face] - z[source])),
        "current_loop": current_loop(line_model),
    }


def _both_sides(x):
    """The x ranges on the full board of a box of the half model: the box and its mirror image.

    A box that reaches x = 0 and its image are one box.
    """
    low, high = max(x[0], 0.0), x[1]
    return [(-high, high)] if low == 0.0 else [(low, high), (-high, -low)]


def _box_on_lines(mesh, *ranges):
    """The box (x, y, z) with its faces on the nearest grid lines; infinite ends at the ends.

    Raises ValueError if a face lies between the lines.
    """
    corners = []
    for lines, (low, high) in zip(mesh, ranges, strict=True):
        corners.append([])
        for value in np.clip((low, high), lines[0], lines[-1]):
            nearest = lines[np.argmin(abs(lines - value))]
            if abs(nearest - value) > 1e-6 * np.diff(lines).min():
                raise ValueError(f"no grid line at {value}")
            corners[-1].append(nearest)
    return _box(*corners)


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


def fit_records(
    sim_dir,
    port,
    frequencies,
    *,
    reference_z=None,
    direction=1,
    min_beta_spacing=MIN_BETA_SPACING,
):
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
        min_beta_spacing=min_beta_spacing,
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
