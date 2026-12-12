"""Lines along z with a known answer, shared by the tests and the validation scripts (Phase 3).

The role of fdtd_cases for Phase 3. Each function builds a line model, runs it and returns what
was measured. `make_solver` turns a model into a solver, for example
lambda model: CompiledFdtd(model, "cpu", np.float64).

Along z a model with one port is laid out as follows, in cells of dz:

    absorbing layer | gap | source | gap g | planes of the port | gap | absorbing layer
          10           10               g      (PLANES - 1) spacing   10        10

The gap g is source_gap unless given. A model may have several ports at different gaps g from the
source, to see how far from the source the planes have to be (plane_position_error). The far gap
then follows the last plane of all.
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
# Gap g from the source to the first plane of a homogeneous line, where the source launches only
# the line mode. Also the shortest gap of all (source_gap).
SOURCE_TO_PLANES = 1 * MM
# On a line with more than one dielectric the source also excites box modes below their cutoff,
# which die out along z. Measured in D-017 with weights="current", on the microstrip of
# analysis/phase3_source_weights.py: (box_mode_decay of the box in 1/m, rounded down; the smallest
# of 1, 2, 3, 4 mm that met T8's limit of 3e-4 in that box), the box at 10 heights first, then the
# box at 15 heights. Only these gaps have been measured; source_gap picks no other.
MEASURED_SOURCE_GAPS = ((1468.0, 1 * MM), (967.8, 2 * MM))
# Top of the band over which static_limit fits a + b f^2 (test T7).
STATIC_FIT_TOP = 4e9  # Hz


@dataclass(frozen=True)
class LineRun:
    line_model: line3d.LineModel
    ports: tuple[line3d.Port, ...]  # one per gap, in the order of the gaps
    solver: object  # after the run; running it further extends the records (fit_line)
    fits: tuple[PortFit, ...]  # one per port
    steps: int  # time steps until the probes were quiet


def box_mode_decay(line_model):
    """Rate (1/m) at which the slowest box mode dies out along z at the top of the band.

    A mode with cutoff f_c has beta^2 = (2 pi / c)^2 (f^2 - f_c^2) in air, so below f_c it decays as
    exp(-alpha z) with alpha = (2 pi / c) sqrt(f_c^2 - f^2), slowest at the highest frequency. f_c
    is line3d.box_cutoff, which extrude keeps above f_max. The near field of a source on a
    microstrip dies out at this rate (design log, D-017).

    box_cutoff fills the box with eps_series, which would multiply alpha by sqrt(eps_series) >= 1.
    That factor is left out: the rate is then a little too slow, so the lookup of source_gap can
    only err toward a longer gap or a raise. The table was built with this same formula.
    """
    cutoff = line3d.box_cutoff(line_model.section)
    return 2 * np.pi / C0 * np.sqrt(cutoff**2 - line_model.f_max**2)


def source_gap(line_model):
    """Gap from the source to the first plane: one that was measured to meet T8 in such a box.

    A homogeneous line gets SOURCE_TO_PLANES. On a line with more than one dielectric the near
    field of the source dies out at the rate box_mode_decay, so a box whose modes die out at least
    as fast as in a box of MEASURED_SOURCE_GAPS can use that box's gap. A slower box, such as the
    microstrip in a box at 20 heights, raises: its gap has to be measured first, with
    analysis/phase3_source_weights.py, and then given to uniform_line (design log, D-017).
    """
    eps_r = line_model.model.eps_r
    if np.all(eps_r == eps_r.flat[0]):
        return SOURCE_TO_PLANES
    decay = box_mode_decay(line_model)
    for measured_decay, gap in MEASURED_SOURCE_GAPS:
        if decay >= measured_decay:
            return gap
    raise ValueError(
        f"no measured source gap for box modes that decay at {decay:.0f} /m, slower than "
        f"{MEASURED_SOURCE_GAPS[-1][0]:.0f} /m; measure it (design log, D-017) and pass gaps"
    )


def uniform_line_model(
    section, frequencies, *, finest, symmetry="even", gaps=None, weights="current"
):
    """The model of uniform_line with its source and ports, before the run: (line_model, ports).

    Port n is named f"port{n}" and its first plane lies gaps[n] after the source. Without gaps
    there is one port, at source_gap.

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
    if gaps is None:
        gaps = (source_gap(short),)

    source = PML_CELLS + GAP_CELLS
    planes = [source + int(round(gap / dz)) + spacing_cells * np.arange(PLANES) for gap in gaps]
    cells_z = max(p[-1] for p in planes) + GAP_CELLS + PML_CELLS
    line_model = line3d.extrude(section, cells_z, finest=finest, f_max=f_high, symmetry=symmetry)
    line3d.add_mode_source(line_model, source, weights=weights)
    ports = tuple(line3d.add_port(line_model, f"port{n}", p) for n, p in enumerate(planes))
    return line_model, ports


def uniform_line(
    make_solver,
    section,
    frequencies,
    *,
    finest,
    cap,
    symmetry="even",
    gaps=None,
    weights="current",
):
    """Waves on a uniform line with a single trace, from a source at one end.

    The source launches the line's mode toward +z (and toward -z, into the near absorbing layer).
    There is one port per gap, its planes starting that gap after the source, or without gaps one
    port at source_gap (uniform_line_model).
    The run stops when the probes are quiet, after at most `cap` steps (line3d.run_until_quiet).
    """
    line_model, ports = uniform_line_model(
        section, frequencies, finest=finest, symmetry=symmetry, gaps=gaps, weights=weights
    )
    solver = make_solver(line_model.model)
    steps = line3d.run_until_quiet(solver, line_model, cap=cap)
    fits = tuple(fit_line(solver, line_model, port, frequencies) for port in ports)
    return LineRun(line_model, ports, solver, fits, steps)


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


def plane_position_error(fit, reference):
    """Larger relative difference of Zc and of eps_eff_corrected between two ports, per frequency.

    The measure of test T8 of the validation: on a uniform line both ports see the same line, so
    any difference comes from fields near the source that have not yet died out, or from a second
    mode, which a fit over a short stretch of line can absorb without a large residual (design log,
    D-013).
    """
    return np.maximum(
        abs(fit.zc / reference.zc - 1),
        abs(fit.eps_eff_corrected / reference.eps_eff_corrected - 1),
    )


def static_limit(frequencies, values, top=STATIC_FIT_TOP):
    """Value at f = 0 of a least squares fit of a + b f^2 to the values at frequencies up to `top`.

    The measure of test T7. On a microstrip, Zc and eps_eff change with frequency; the first change
    to the static field is of order f^2. The limit is what Laplace computes on the same grid.
    """
    frequencies = np.asarray(frequencies, dtype=float)
    low = frequencies <= top
    basis = np.column_stack([np.ones(low.sum()), (frequencies[low] / top) ** 2])
    (limit, _), *_ = np.linalg.lstsq(basis, np.asarray(values)[low], rcond=None)
    return limit
