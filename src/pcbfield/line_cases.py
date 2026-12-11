"""Lines along z with a known answer, shared by the tests and the validation scripts (Phase 3).

The role of fdtd_cases for Phase 3. Each function builds a line model, runs it and returns what
was measured. `make_solver` turns a model into a solver, for example
lambda model: CompiledFdtd(model, "cpu", np.float64).

Along z a model with one port is laid out as follows, in cells of dz:

    absorbing layer | gap | source | gap g | planes of the port | gap | absorbing layer
          10           10               g      (PLANES - 1) spacing   10        10
"""

from dataclasses import dataclass

import numpy as np

from pcbfield import line3d
from pcbfield.fdtd_model import C0
from pcbfield.fdtd_theory import yee_line_wavenumber
from pcbfield.impedance import mode_capacitances
from pcbfield.transmission import PortFit, fit_port, plane_spacing

MM = 1e-3
PML_CELLS = 10
GAP_CELLS = 10  # between an absorbing layer and the source or the planes
PLANES = 5  # of a port
SOURCE_TO_PLANES = 1 * MM  # gap g from the source to the first plane of a homogeneous line


@dataclass(frozen=True)
class LineRun:
    line_model: line3d.LineModel
    port: line3d.Port
    solver: object  # after the run; running it further extends the records (fit_line)
    fit: PortFit
    steps: int  # time steps until the probes were quiet


def uniform_line_model(
    section, frequencies, *, finest, symmetry="even", gap=SOURCE_TO_PLANES, weights="current"
):
    """The model of uniform_line with its source and port, before the run: (line_model, port).

    The planes are as far apart as transmission.plane_spacing allows over the band: beta at the
    top of the band is at most that of the grid in the densest dielectric of the section, and beta
    at the bottom at least that of the static eps_eff, which dispersion only raises.
    """
    if len(section.signals) != 1:
        raise ValueError("uniform_line needs a single trace")
    frequencies = np.asarray(frequencies, dtype=float)
    f_low, f_high = frequencies.min(), frequencies.max()
    # A short model of the same cross-section, for the time step and the grid across the line.
    short = line3d.extrude(
        section, 2 * PML_CELLS + 1, finest=finest, f_max=f_high, symmetry=symmetry
    )
    dz, dt = line3d.DZ, short.model.dt

    (c, c_air), *_ = mode_capacitances(section, short.full_grid)
    beta_low = 2 * np.pi * f_low * np.sqrt(c / c_air) / C0
    beta_high = yee_line_wavenumber(f_high, short.model.eps_r.max(), dz, dt)
    spacing_cells = int(round(plane_spacing(beta_low, beta_high, dz) / dz))

    source = PML_CELLS + GAP_CELLS
    first = source + int(round(gap / dz))
    planes = first + spacing_cells * np.arange(PLANES)
    cells_z = planes[-1] + GAP_CELLS + PML_CELLS
    line_model = line3d.extrude(section, cells_z, finest=finest, f_max=f_high, symmetry=symmetry)
    line3d.add_mode_source(line_model, source, weights=weights)
    port = line3d.add_port(line_model, "port", planes)
    return line_model, port


def uniform_line(
    make_solver,
    section,
    frequencies,
    *,
    finest,
    cap,
    symmetry="even",
    gap=SOURCE_TO_PLANES,
    weights="current",
):
    """Waves on a uniform line with a single trace, from a source at one end.

    The source launches the line's mode toward +z (and toward -z, into the near absorbing layer).
    The port's planes start `gap` after the source (uniform_line_model). The run stops when the
    probes are quiet, after at most `cap` steps (line3d.run_until_quiet).
    """
    line_model, port = uniform_line_model(
        section, frequencies, finest=finest, symmetry=symmetry, gap=gap, weights=weights
    )
    solver = make_solver(line_model.model)
    steps = line3d.run_until_quiet(solver, line_model, cap=cap)
    fit = fit_line(solver, line_model, port, frequencies)
    return LineRun(line_model, port, solver, fit, steps)


def fit_line(solver, line_model, port, frequencies):
    """transmission.fit_port on the records of the solver so far.

    The reference plane is the first plane of the port, facing +z. So A is the wave from the
    source and B what the far absorbing layer sends back.
    """
    voltage, current = line3d.port_spectra(solver, line_model, port, frequencies)
    return fit_port(
        frequencies,
        voltage,
        port.voltage_z,
        current,
        port.current_z,
        reference_z=port.voltage_z[0],
        direction=1,
        dz=line3d.DZ,
        dt=line_model.model.dt,
    )
