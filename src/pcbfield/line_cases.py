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

A device under test (DUT) is a material or a conductor over a range of z (design log, D-018). The
devices here fill the whole cross-section of a line filled with one dielectric, such as a
stripline. The line is then one dielectric at every plane, so its field across the line is the
static pattern everywhere, and the chain of fdtd_theory.discrete_line is its exact reference:

- shorted_line: one port, then a conducting sheet across the line, which reflects with -1;
- dielectric_section: a section of another dielectric between two ports, which gives S;
- uniform_line with a conductivity: a lossy line.

A wider piece of the trace (wide_trace_model) has no exact reference; it gives the FDTD here and
openEMS the same discontinuity for the cross-check (design log, D-026). A plain piece of the line
(line_two_port_model) is the device of the board's results.

A model with two ports is laid out as follows, in cells of dz, and runs once with each source:

    layer | gap | source 1 | g | port 1 | 5 | DUT | 5 | port 2 | g | source 2 | gap | layer

wide_trace_model may put the planes further from the device than these 5 cells.

A symmetric pair of traces is measured one mode at a time (pair_mode): the even and the odd mode
in half models, and the differential impedance in the full model, laid out like uniform_line. A
pair with more than one dielectric, such as a microstrip pair, is given its gaps and the spacing of
its planes (design log, D-031).
"""

from dataclasses import dataclass

import numpy as np

from pcbfield import line3d
from pcbfield.fdtd_model import C0
from pcbfield.fdtd_theory import discrete_line, lossy_permittivity, yee_line_wavenumber
from pcbfield.formulas import microstrip_dispersion_kirschning_jansen
from pcbfield.impedance import mode_capacitances
from pcbfield.transmission import (
    MIN_BETA_SPACING,
    PortFit,
    abcd_to_s,
    fit_port,
    line_abcd,
    plane_spacing,
    s_from_runs,
)

MM = 1e-3
PML_CELLS = 10
GAP_CELLS = 10  # between an absorbing layer and the source or the planes
PLANES = 5  # of a port
DEVICE_GAP_CELLS = 5  # between the last plane of a port and a device under test
EVERYWHERE = (-np.inf, np.inf)
# Gap g from the source to the first plane of a homogeneous line, where the source launches only
# the line mode. Also the shortest gap of all (source_gap).
SOURCE_TO_PLANES = 1 * MM
# The rule of the source gap (design log, D-017 and D-025): the gap is the smallest of
# CANDIDATE_GAPS whose planes give the Zc and corrected eps_eff of planes REFERENCE_GAP from the
# source within T8_LIMIT at every frequency of the band (plane_position_error, rule_gap).
CANDIDATE_GAPS = tuple(g * MM for g in (1, 2, 3, 4, 6, 8))
REFERENCE_GAP = 12 * MM
T8_LIMIT = 3e-4
# On a line with more than one dielectric the source also excites box modes below their cutoff,
# which die out along z. Measured with weights="current" on the microstrip of
# analysis/phase3_source_weights.py: (box_mode_decay of the box in 1/m, rounded down; the gap of
# the rule in that box), the boxes at 10, 15 and 20 heights in that order. Only these gaps have
# been measured; source_gap picks no other.
MEASURED_SOURCE_GAPS = ((1468.0, 1 * MM), (967.8, 2 * MM), (688.1, 2 * MM))
# Top of the band over which static_limit fits a + b f^2 (test T7).
STATIC_FIT_TOP = 4e9  # Hz


@dataclass(frozen=True)
class LineRun:
    line_model: line3d.LineModel
    ports: tuple[line3d.Port, ...]  # one per gap, in gap order; pair_mode: per gap and trace
    solver: object  # after the run; running it further extends the records (fit_line)
    fits: tuple[PortFit, ...]  # one per port; pair_mode: one per gap, for the mode
    steps: int  # time steps until the probes were quiet


@dataclass(frozen=True)
class TwoPortRun:
    """A device between two ports, run once with each source (transmission.s_from_runs)."""

    runs: tuple[LineRun, LineRun]  # run j excites port j; each fits every port
    faces: tuple[int, int]  # planes k of the two faces of the device, the reference planes
    s: np.ndarray  # shape (frequencies, 2, 2), of the first pair of ports, referred to their Zc
    groups: tuple[np.ndarray, ...]  # S of every pair of ports, in their order; groups[0] is s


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
    microstrip in a box at 25 heights, raises: its gap has to be measured first, with
    analysis/phase3_source_weights.py, and then given to uniform_line (design log, D-017, D-025).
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
        f"{MEASURED_SOURCE_GAPS[-1][0]:.0f} /m; measure it (design log, D-025) and pass gaps"
    )


def uniform_line_model(
    section,
    frequencies,
    *,
    finest,
    symmetry="even",
    gaps=None,
    weights="current",
    conductivity=0.0,
    growth=1.2,
    spacing=None,
    min_beta_spacing=MIN_BETA_SPACING,
):
    """The model of uniform_line with its source and ports, before the run: (line_model, ports).

    Port n is named f"port{n}" and its first plane lies gaps[n] after the source. Without gaps
    there is one port, at source_gap. A conductivity in S/m is given to the whole cross-section,
    which must be filled with one dielectric (one_dielectric), but only between the two absorbing
    layers: the layers have no alpha (B-014) and do not damp the slow, diffusive field that a
    conducting dielectric leaves at low frequencies (D-018). finest and growth are those of
    make_grid, the grid across the line.

    spacing, in m, replaces the spacing of the planes that _short_model chooses. That choice takes
    beta at the top of the band from the densest dielectric, which on a microstrip on eps_r 10.2
    leaves no spacing for 1 to 20 GHz. fit_port still checks beta times the spacing at every
    frequency and raises if it leaves the allowed range. min_beta_spacing is the lower bound of
    that range, for the spacing chosen here and for the fits (design log, D-029).
    """
    short, spacing = _short_model(
        section,
        frequencies,
        finest,
        symmetry,
        growth=growth,
        spacing=spacing,
        min_beta_spacing=min_beta_spacing,
    )
    if gaps is None:
        gaps = (source_gap(short),)

    source = PML_CELLS + GAP_CELLS
    planes = [source + _cells(gap) + spacing * np.arange(PLANES) for gap in gaps]
    cells_z = max(p[-1] for p in planes) + GAP_CELLS + PML_CELLS
    line_model = _extrude(short, cells_z, finest)
    if conductivity:
        eps_r, _ = one_dielectric(line_model)
        z = line_model.model.lines[2]
        fill(line_model, (z[PML_CELLS], z[cells_z - PML_CELLS]), eps_r, conductivity)
    line3d.add_mode_source(line_model, source, weights=weights)
    ports = tuple(line3d.add_port(line_model, f"port{n}", p) for n, p in enumerate(planes))
    return line_model, ports


def _short_model(
    section,
    frequencies,
    finest,
    symmetry,
    traces=1,
    growth=1.2,
    spacing=None,
    min_beta_spacing=MIN_BETA_SPACING,
):
    """A short model of the section and the spacing of the planes of a port, in cells.

    The short model gives the time step and the grid across the line. The planes are as far apart
    as transmission.plane_spacing allows over the band: beta at the top of the band is at most that
    of the grid in the densest dielectric of the section, and beta at the bottom at least that of
    the smallest static eps_eff of the modes, which dispersion only raises. The section must have
    `traces` traces. A given spacing in m is used instead; it must be a whole number of cells.
    """
    if len(section.signals) != traces:
        need = "a single trace" if traces == 1 else "a pair of traces"
        raise ValueError(f"this line case needs {need}")
    frequencies = np.asarray(frequencies, dtype=float)
    f_low, f_high = frequencies.min(), frequencies.max()
    short = line3d.extrude(
        section, 2 * PML_CELLS + 1, finest=finest, f_max=f_high, symmetry=symmetry, growth=growth
    )
    if spacing is not None:
        if not np.isclose(spacing, _cells(spacing) * line3d.DZ, rtol=0, atol=1e-9 * line3d.DZ):
            raise ValueError("the spacing of the planes must be a whole number of cells of dz")
        return short, _cells(spacing)
    return short, plane_spacing_cells(short, (f_low, f_high), min_beta_spacing)


def plane_spacing_cells(line_model, frequencies, min_beta_spacing=MIN_BETA_SPACING):
    """The spacing of the planes of a port on the line, in cells of dz, for the band of frequencies.

    As far apart as transmission.plane_spacing allows: beta at the top of the band is at most that
    of the grid in the densest dielectric of the model, and beta at the bottom at least that of the
    smallest static eps_eff of the line's modes (_lowest_beta). Raises ValueError if no spacing
    keeps beta times the spacing at least min_beta_spacing at the bottom of the band.
    """
    frequencies = np.asarray(frequencies, dtype=float)
    model = line_model.model
    beta_low = _lowest_beta(line_model, frequencies.min())
    beta_high = yee_line_wavenumber(frequencies.max(), model.eps_r.max(), line3d.DZ, model.dt)
    spacing = plane_spacing(beta_low, beta_high, line3d.DZ, min_beta_spacing=min_beta_spacing)
    return _cells(spacing)


def _lowest_beta(short, f_low):
    """A lower bound of beta at f_low: that of the smallest static eps_eff of the modes.

    Laplace on the grid of the model; dispersion only raises eps_eff above its static value.
    """
    # Rows (c, c_air), one per mode.
    capacitances = mode_capacitances(short.section, short.full_grid)
    eps_eff_low = np.min(capacitances[:, 0] / capacitances[:, 1])
    return 2 * np.pi * f_low * np.sqrt(eps_eff_low) / C0


def smallest_plane_spacing(section, frequencies, *, finest, growth=1.2):
    """The smallest plane spacing with beta spacing >= MIN_BETA_SPACING at the lowest frequency.

    In m, a whole number of cells of dz.

    For a line on which _short_model may find no spacing, such as the board's microstrip pair at
    s = w over 1 to 20 GHz: it bounds beta at the top of the band by the grid's beta in the
    densest dielectric, which is too high (design log, D-024, D-031). beta at the bottom is that of
    the smallest static eps_eff of the modes (_lowest_beta), so the spacing serves the run of every
    mode. The true beta at the top is lower than the bound; fit_port checks beta times the spacing
    at every frequency and raises if it leaves the allowed range. Pass the result to pair_mode or
    uniform_line.
    """
    short = line3d.extrude(
        section,
        2 * PML_CELLS + 1,
        finest=finest,
        f_max=np.max(frequencies),
        growth=growth,
    )
    beta_low = _lowest_beta(short, np.min(frequencies))
    return int(np.ceil(MIN_BETA_SPACING / (beta_low * line3d.DZ))) * line3d.DZ


def _extrude(short, cells_z, finest):
    """The section of a short model extruded to cells_z cells, with the same grid across it."""
    return line3d.extrude(
        short.section,
        cells_z,
        finest=finest,
        f_max=short.f_max,
        symmetry=short.symmetry,
        growth=short.growth,
    )


def _cells(length):
    """A length along z in whole cells of dz."""
    return int(round(length / line3d.DZ))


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
    conductivity=0.0,
    growth=1.2,
    spacing=None,
    quiet=1e-6,
    min_beta_spacing=MIN_BETA_SPACING,
):
    """Waves on a uniform line with a single trace, from a source at one end.

    The source launches the line's mode toward +z (and toward -z, into the near absorbing layer).
    There is one port per gap, its planes starting that gap after the source, or without gaps one
    port at source_gap (uniform_line_model). With a conductivity the line is lossy; its exact
    gamma and Zc are those of lossy_line_reference.
    The run stops when the probes are quiet, after at most `cap` steps (line3d.run_until_quiet);
    a test whose limit is near `quiet` must pass a smaller one (design log, B-015).
    min_beta_spacing is the lower bound of transmission.fit_port, for the spacing and the fits.
    """
    line_model, ports = uniform_line_model(
        section,
        frequencies,
        finest=finest,
        symmetry=symmetry,
        gaps=gaps,
        weights=weights,
        conductivity=conductivity,
        growth=growth,
        spacing=spacing,
        min_beta_spacing=min_beta_spacing,
    )
    solver = make_solver(line_model.model)
    steps = line3d.run_until_quiet(solver, line_model, cap=cap, quiet=quiet)
    fits = tuple(
        fit_line(solver, line_model, port, frequencies, min_beta_spacing=min_beta_spacing)
        for port in ports
    )
    return LineRun(line_model, ports, solver, fits, steps)


def fit_line(
    solver,
    line_model,
    port,
    frequencies,
    *,
    reference_z=None,
    direction=1,
    min_beta_spacing=MIN_BETA_SPACING,
):
    """transmission.fit_port on the records of the solver so far.

    Without reference_z the reference plane is the first plane of the port, facing +z. So A is the
    wave from the source and B what the far absorbing layer sends back. A port in front of a device
    has its reference plane at the face of the device and faces it: direction -1 if the device
    lies at smaller z. min_beta_spacing is the lower bound of fit_port.
    """
    voltage, current = line3d.port_spectra(solver, line_model, port, frequencies)
    if reference_z is None:
        reference_z = port.voltage_z[0]
    return _fit(
        frequencies,
        voltage,
        current,
        port,
        reference_z,
        direction,
        line_model.model.dt,
        min_beta_spacing,
    )


def _fit(
    frequencies,
    voltage,
    current,
    port,
    reference_z,
    direction,
    dt,
    min_beta_spacing=MIN_BETA_SPACING,
):
    return fit_port(
        frequencies,
        voltage,
        port.voltage_z,
        current,
        port.current_z,
        reference_z=reference_z,
        direction=direction,
        dz=line3d.DZ,
        dt=dt,
        min_beta_spacing=min_beta_spacing,
    )


# ---- devices under test --------------------------------------------------------------------------


def one_dielectric(line_model):
    """(eps_r, conductivity) of a line model filled with one material; ValueError otherwise.

    The exact references below hold only for such a line, a stripline for example: its field
    across the line is the static pattern at every plane, so the grid is a chain along z.
    """
    return _one_material(line_model.model.eps_r, line_model.model.conductivity)


def _one_material(eps_r, conductivity):
    """(eps_r, conductivity) of cells that all hold the same material; ValueError otherwise."""
    if np.any(eps_r != eps_r.flat[0]) or np.any(conductivity != conductivity.flat[0]):
        raise ValueError("the line must be filled with one dielectric, such as a stripline")
    return eps_r.flat[0], conductivity.flat[0]


def fill(line_model, z_range, eps_r, conductivity=0.0):
    """Give the whole cross-section between z_range = (z0, z1) another material, a device.

    The cells whose centres lie between z0 and z1 change (FdtdModel.add_dielectric). The traces
    stay: they are conducting edges of the grid, not cells.
    """
    line_model.model.add_dielectric(EVERYWHERE, EVERYWHERE, z_range, eps_r, conductivity)


def shorted_line_model(section, frequencies, *, finest, symmetry="even"):
    """One port, then a conducting sheet across the line: (line_model, port, sheet).

    sheet is the plane k of the sheet, where all E across the line is zero. The planes start
    source_gap after the source, and the sheet lies DEVICE_GAP_CELLS after the last plane.
    """
    short, spacing = _short_model(section, frequencies, finest, symmetry)
    source = PML_CELLS + GAP_CELLS
    planes = source + _cells(source_gap(short)) + spacing * np.arange(PLANES)
    sheet = planes[-1] + DEVICE_GAP_CELLS
    line_model = _extrude(short, sheet + GAP_CELLS + PML_CELLS, finest)
    z = line_model.model.lines[2][sheet]
    line_model.model.add_conductor(EVERYWHERE, EVERYWHERE, (z, z))
    line3d.add_mode_source(line_model, source)
    return line_model, line3d.add_port(line_model, "port0", planes), sheet


def shorted_line(make_solver, section, frequencies, *, finest, cap, symmetry="even"):
    """A line shorted by a conducting sheet, with its port referred to the sheet.

    The sheet makes V zero at its plane. Between the planes and the sheet there are only the two
    waves of the line, so their sum is zero at the sheet too, and B / A there is -1 exactly on the
    grid. Returns a LineRun with one fit, whose reference plane is the sheet.
    """
    line_model, port, sheet = shorted_line_model(
        section, frequencies, finest=finest, symmetry=symmetry
    )
    solver = make_solver(line_model.model)
    steps = line3d.run_until_quiet(solver, line_model, cap=cap)
    z = line_model.model.lines[2][sheet]
    fit = fit_line(solver, line_model, port, frequencies, reference_z=z)
    return LineRun(line_model, (port,), solver, (fit,), steps)


def _two_port_layout(spacing, gap, device_cells, device_gap):
    """Planes k of a two-port model along z: (sources, before, faces, behind, cells_z).

    before and behind are the planes of port 0 and port 1, and faces the planes where the device
    starts and ends. gap is the distance from a source to the nearest plane of its port and
    device_gap from the device to the nearest planes, both in m.
    """
    gap, device_gap = _cells(gap), _cells(device_gap)
    first_source = PML_CELLS + GAP_CELLS
    before = first_source + gap + spacing * np.arange(PLANES)
    start = before[-1] + device_gap
    faces = (start, start + device_cells)
    behind = faces[1] + device_gap + spacing * np.arange(PLANES)
    sources = (first_source, behind[-1] + gap)
    return sources, before, faces, behind, sources[1] + GAP_CELLS + PML_CELLS


def dielectric_section_model(
    section, frequencies, *, eps_r, length, finest, excite, symmetry="even"
):
    """A section of another dielectric between two ports, with the source of port `excite`.

    Returns (line_model, ports, faces): ports[0] lies before the section and ports[1] behind it,
    and faces are the planes k where the section starts and ends. It fills the whole cross-section
    over `length`, rounded to whole cells. The line must be filled with one dielectric.
    """
    short, spacing = _short_model(section, frequencies, finest, symmetry)
    sources, before, faces, behind, cells_z = _two_port_layout(
        spacing, source_gap(short), _cells(length), DEVICE_GAP_CELLS * line3d.DZ
    )
    line_model = _extrude(short, cells_z, finest)
    one_dielectric(line_model)
    z = line_model.model.lines[2]
    fill(line_model, (z[faces[0]], z[faces[1]]), eps_r)
    line3d.add_mode_source(line_model, sources[excite])
    ports = tuple(
        line3d.add_port(line_model, f"port{n}", p) for n, p in enumerate((before, behind))
    )
    return line_model, ports, faces


# Each port faces the device: port 0 lies before it (+1), port 1 behind it (-1).
DIRECTIONS = (1, -1)


def echo_steps(line_model):
    """Time steps for a wave to run twice the length of the model, at its slowest, plus the pulse.

    The waves the far absorbing layer sends back reach the port near the source only after the
    pulse has passed it and its probes have been quiet for a while. A two-port run must not stop
    in that pause (design log, B-018). Twice the length of the model at c / sqrt(largest eps_r)
    is longer than the way from the source to the far layer and back to any plane.
    """
    model = line_model.model
    length = model.lines[2][-1] - model.lines[2][0]
    speed = C0 / np.sqrt(model.eps_r.max())
    pulse = max(len(source.waveform) for source in model.sources)
    return int(np.ceil(2 * length / speed / model.dt)) + pulse


def two_port(
    make_solver, build, frequencies, *, cap, quiet=1e-6, min_beta_spacing=MIN_BETA_SPACING
):
    """S of a device between two ports, from one run per port (transmission.s_from_runs).

    build(excite) returns (line_model, ports, faces) with the source of port `excite`. The
    reference planes are the faces of the device, so S belongs to the device alone. It is
    referred to the Zc of the ports. Each run lasts at least echo_steps, so that what the far
    absorbing layer sends back is in the records of both ports.

    The ports come in pairs, one before and one behind the device: ports[0] and ports[1], then
    optionally more pairs at other planes, such as the two sets of planes on each line of a via
    (design log, D-033). Each pair gives its own S (two_port_s). min_beta_spacing is the lower
    bound of the fits (fit_line).
    """
    runs = []
    for excite in (0, 1):
        line_model, ports, faces = build(excite)
        solver = make_solver(line_model.model)
        steps = line3d.run_until_quiet(
            solver, line_model, cap=cap, quiet=quiet, min_steps=echo_steps(line_model)
        )
        fits = two_port_fits(
            solver, line_model, ports, faces, frequencies, min_beta_spacing=min_beta_spacing
        )
        runs.append(LineRun(line_model, ports, solver, fits, steps))
    return two_port_s(runs, faces)


def two_port_fits(
    solver, line_model, ports, faces, frequencies, *, min_beta_spacing=MIN_BETA_SPACING
):
    """fit_line of every port of a two-port run on the records so far, one fit per port.

    The ports come in pairs (before, behind) of the device. Each port is referred to its face of
    the device and faces it (DIRECTIONS). Called again after the run has been continued, it fits
    the longer records.
    """
    if len(ports) % 2:
        raise ValueError("the ports of a two-port come in pairs, before and behind the device")
    z = line_model.model.lines[2]
    return tuple(
        fit_line(
            solver,
            line_model,
            port,
            frequencies,
            reference_z=z[faces[n % 2]],
            direction=DIRECTIONS[n % 2],
            min_beta_spacing=min_beta_spacing,
        )
        for n, port in enumerate(ports)
    )


def two_port_s(runs, faces):
    """The TwoPortRun of two runs, with S of every pair of ports (transmission.s_from_runs)."""
    count = len(runs[0].fits)
    groups = tuple(s_from_runs([run.fits[n : n + 2] for run in runs]) for n in range(0, count, 2))
    return TwoPortRun(tuple(runs), faces, groups[0], groups)


def dielectric_section(
    make_solver, section, frequencies, *, eps_r, length, finest, cap, symmetry="even"
):
    """S of a section of another dielectric between two ports, from one run per port.

    The reference planes are the faces of the section, so S belongs to the section alone. It is
    referred to the Zc of the ports, which is that of the line on both sides.
    """

    def build(excite):
        return dielectric_section_model(
            section,
            frequencies,
            eps_r=eps_r,
            length=length,
            finest=finest,
            excite=excite,
            symmetry=symmetry,
        )

    return two_port(make_solver, build, frequencies, cap=cap)


def wide_trace_model(
    section,
    frequencies,
    *,
    half_width,
    length,
    finest,
    excite,
    gap=None,
    device_gap=DEVICE_GAP_CELLS * line3d.DZ,
    symmetry="even",
    growth=1.2,
):
    """A wider piece of the trace between two ports, with the source of port `excite`.

    The device of the cross-check with openEMS (design log, D-026): over `length`, rounded to whole
    cells, the trace reaches from -half_width to +half_width, as thick as before. Both edges must
    lie on grid lines of the model, so that the conductor covers whole cells; take half_width
    from the grid (wide_trace_half_width). gap is the distance from each source to its planes,
    source_gap unless given, and device_gap that from the device to the planes, both in m.

    Returns (line_model, ports, faces) like dielectric_section_model. Unlike the devices above it
    has no exact reference: its use is to give two solvers the same discontinuity.
    """
    short, spacing = _short_model(section, frequencies, finest, symmetry, growth=growth)
    if gap is None:
        gap = source_gap(short)
    sources, before, faces, behind, cells_z = _two_port_layout(
        spacing, gap, _cells(length), device_gap
    )
    line_model = _extrude(short, cells_z, finest)
    x = line_model.full_grid.x
    if not np.any(np.isclose(x, half_width, rtol=0, atol=1e-6 * finest)):
        raise ValueError("the edges of the wider trace must lie on grid lines")
    (trace,) = section.signals
    if half_width <= trace.x1:
        raise ValueError("the wider trace must be wider than the trace")
    z = line_model.model.lines[2]
    line_model.model.add_conductor(
        (-half_width, half_width), (trace.y0, trace.y1), (z[faces[0]], z[faces[1]])
    )
    line3d.add_mode_source(line_model, sources[excite])
    ports = tuple(
        line3d.add_port(line_model, f"port{n}", p) for n, p in enumerate((before, behind))
    )
    return line_model, ports, faces


def wide_trace_half_width(line_model, half_width):
    """The grid line of the full grid nearest to half_width, for wide_trace_model."""
    x = line_model.full_grid.x
    return float(x[np.argmin(abs(x - half_width))])


def edge_permittivity(line_model):
    """eps_r of the edges across the line at each plane k, as the solver has it: c dt / cb.

    Taken at the Ey edge of the voltage path on the ground plane; on a line filled with one
    dielectric at every plane, every edge of a plane has the same value. Between two sections it
    is the mean of the two (FdtdModel.e_coefficients). NaN at a plane whose edges are fixed to
    zero. Raises ValueError for a lossy line, where cb also holds the loss.
    """
    model = line_model.model
    if np.any(model.conductivity):
        raise ValueError("edge_permittivity is for lossless lines")
    cb = model.e_coefficients()["Ey"][1][line3d.trace_nodes(line_model).center, 0, :]
    return np.divide(C0 * model.dt, cb, out=np.full(cb.shape, np.nan), where=cb > 0)


def chain_s_parameters(line_model, ports, faces, frequencies):
    """S of the device of a dielectric_section model from the exact chain of the grid.

    fdtd_theory.discrete_line gets the solver's edge permittivity at each plane from the first
    plane of port 0 to one plane behind the last plane of port 1, with Laplace's capacitance of
    the line with air on the same grid. It is solved once from each end, with only an outgoing
    wave behind that end. Its V and I at the planes of the ports go through the same fit as the
    records of a run, so S follows in the same way (test T5).
    """
    model = line_model.model
    frequencies = np.asarray(frequencies, dtype=float)
    (_, c_air), *_ = mode_capacitances(line_model.section, line_model.full_grid)
    first, last = ports[0].planes[0], ports[1].planes[-1] + 1
    eps = edge_permittivity(line_model)[first : last + 1]
    z = model.lines[2]

    runs = []
    for excite in (0, 1):
        if excite == 0:
            voltage, current = discrete_line(eps, c_air, line3d.DZ, model.dt, frequencies)
            shift = 0  # row k - first of the current lies at k + 1/2
        else:
            # Sent from the other end: reversed, row k - first of the current lies at k - 1/2.
            voltage, current = discrete_line(eps[::-1], c_air, line3d.DZ, model.dt, frequencies)
            voltage, current = voltage[::-1], -current[::-1]
            shift = 1
        fits = []
        for port, face, direction in zip(ports, faces, DIRECTIONS, strict=True):
            rows = np.array(port.planes) - first
            v, i = voltage[rows], current[rows + shift]
            fits.append(_fit(frequencies, v, i, port, z[face], direction, model.dt))
        runs.append(fits)
    return s_from_runs(runs)


def junction_s_parameters(line_model, faces, eps_r, frequencies):
    """S of the section of a dielectric_section model as a line between two ideal junctions.

    The section has the grid's beta in eps_r (fdtd_theory.yee_line_wavenumber) and
    Zc = Z_air / sqrt(eps_r), the ports Zc = Z_air / sqrt(eps of the line), with
    Z_air = 1 / (c C_air) of Laplace on the same grid. Its length is the distance between the
    faces. This is not exact: at a face the grid has the mean of the two permittivities, so the
    junction is ideal only up to terms of order dz (test T5b).
    """
    model = line_model.model
    (_, c_air), *_ = mode_capacitances(line_model.section, line_model.full_grid)
    z_air = 1 / (C0 * c_air)
    eps_line = edge_permittivity(line_model)[faces[0] - 1]
    gamma = 1j * yee_line_wavenumber(frequencies, eps_r, line3d.DZ, model.dt)
    length = (faces[1] - faces[0]) * line3d.DZ
    return abcd_to_s(line_abcd(gamma, z_air / np.sqrt(eps_r), length), z_air / np.sqrt(eps_line))


def lossy_line_reference(line_model, frequencies):
    """gamma and Zc of a line model filled with one lossy dielectric (test T6).

    With the permittivity eps the solver gives such a dielectric (fdtd_theory.lossy_permittivity),
    the relations of a lossless line hold: (2/dz) sinh(gamma dz / 2) = j (omega~ / c) sqrt(eps),
    which yee_line_wavenumber solves, and Zc = Z_air / sqrt(eps), with Z_air = 1 / (c C_air) of
    Laplace on the same grid. The material is read from the cells between the absorbing layers,
    the only ones that conduct (uniform_line_model).
    """
    model = line_model.model
    inside = slice(PML_CELLS, model.cells[2] - PML_CELLS)
    eps_r, conductivity = _one_material(model.eps_r[:, :, inside], model.conductivity[:, :, inside])
    eps = lossy_permittivity(eps_r, conductivity, frequencies, model.dt)
    (_, c_air), *_ = mode_capacitances(line_model.section, line_model.full_grid)
    gamma = 1j * yee_line_wavenumber(frequencies, eps, line3d.DZ, model.dt)
    return gamma, 1 / (C0 * c_air * np.sqrt(eps))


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


def rule_gap(gaps, largest_differences, limit=T8_LIMIT):
    """The smallest gap whose largest T8 difference is at most the limit, or None if none is.

    largest_differences[n] is the largest plane_position_error over the band between the planes
    at gaps[n] and those at REFERENCE_GAP. The gaps must be in increasing order (D-025).
    """
    if list(gaps) != sorted(gaps):
        raise ValueError("the gaps of the rule must be in increasing order")
    if len(gaps) != len(largest_differences):
        raise ValueError("the rule needs one largest difference per gap")
    for gap, difference in zip(gaps, largest_differences, strict=True):
        if difference <= limit:
            return gap
    return None


def static_limit(frequencies, values, top=STATIC_FIT_TOP):
    """Value at f = 0 of a least squares fit of a + b f^2 to the values at frequencies up to `top`.

    The measure of test T7. On a microstrip, Zc and eps_eff change with frequency; the first change
    to the static field is of order f^2. The limit is what Laplace computes on the same grid.
    """
    return static_fit(frequencies, values, 0.0, top)


def static_fit(frequencies, values, at, top=STATIC_FIT_TOP):
    """The fit a + b f^2 of static_limit, evaluated at the frequencies `at`.

    Phase 4 publishes the modes of the microstrip pairs below the lowest frequency of their runs,
    1 GHz, with this fit over 1 to 4 GHz (design log, V-011): the first change from the static value
    is of order f^2, and the fit tends to the static value, which test T18 checks against Laplace.
    """
    frequencies = np.asarray(frequencies, dtype=float)
    low = frequencies <= top
    basis = np.column_stack([np.ones(low.sum()), (frequencies[low] / top) ** 2])
    (a, b), *_ = np.linalg.lstsq(basis, np.asarray(values)[low], rcond=None)
    return a + b * (np.asarray(at, dtype=float) / top) ** 2


def static_correction_difference(fit, same_grid, other_fit, other_same_grid):
    """Relative differences of the statically corrected Zc and eps_eff of two runs: (zc, eps_eff).

    Per frequency; the measure of tests T9, T10 and of the boxes of T11. A published value is
    Phase 1's static value times Zc / Z_G or eps_eff / eps_eff_G, with Z_G and eps_eff_G of Laplace
    on the grid and in the box of the run (same_grid, an impedance.Line; design log, D-023). Two
    runs of the same line on two grids, or in two boxes, share Phase 1's value, so their published
    values differ as these ratios do.
    """
    zc = (fit.zc / same_grid.z0) / (other_fit.zc / other_same_grid.z0)
    eps_eff = (fit.eps_eff_corrected / same_grid.eps_eff) / (
        other_fit.eps_eff_corrected / other_same_grid.eps_eff
    )
    return abs(zc - 1), abs(eps_eff - 1)


def kirschning_jansen_error(fit, frequencies, *, width, height, eps_r):
    """(eps_eff_0, eps_eff of Kirschning and Jansen, relative error of the fit), per frequency.

    The measure of test T11, for a microstrip of zero thickness. The formula is given the static
    eps_eff of the run itself, static_limit of its corrected eps_eff, so that only the rise with
    frequency is compared, not the static solution (design log, D-019).
    """
    frequencies = np.asarray(frequencies, dtype=float)
    eps_eff_0 = static_limit(frequencies, fit.eps_eff_corrected).real
    formula = microstrip_dispersion_kirschning_jansen(
        width / height, eps_r, eps_eff_0, frequencies * height
    )
    return eps_eff_0, formula, abs(fit.eps_eff_corrected / formula - 1)


# ---- pairs of traces -----------------------------------------------------------------------------

# The modes that pair_mode measures, and the symmetry of the model of each.
PAIR_MODES = {"even": "even", "odd": "odd", "differential": "none"}
ODD_VOLTAGES = (1.0, -1.0)


def pair_mode_model(section, frequencies, *, finest, mode, growth=1.2, gaps=None, spacing=None):
    """The model of pair_mode with its source and ports, before the run: (line_model, ports).

    "even" and "odd" are half models, laid out like uniform_line, with ports on the second trace,
    the one at x > 0. "differential" is the full model with the source of the odd mode,
    ODD_VOLTAGES, and a port on each trace at the same planes.

    Without gaps there is one set of planes, source_gap after the source, and its ports are named
    f"trace{t}". With gaps there is a set of planes gaps[n] after the source for each n, and its
    ports are named f"port{n}.trace{t}". The ports come in the order of the gaps, and for each gap
    in the order of the traces. spacing, in m, replaces the spacing of the planes that _short_model
    chooses, as in uniform_line_model.

    A pair with more than one dielectric, a microstrip pair for example, needs both gaps and
    spacing (design log, D-031). Its gap from the source to the planes is unmeasured: D-017
    measured it on a microstrip with one trace, and a near field of the source would not show in
    the residual of the fit (D-013). So the caller gives several gaps and judges them by the rule
    of D-025 (rule_gap). The spacing is given so that the runs of every mode and spacing follow one
    rule (smallest_plane_spacing): _short_model finds a spacing for some microstrip pairs but none
    for the closest. A pair in one dielectric, a stripline for example, needs neither.
    finest and growth are those of make_grid, the grid across the line.
    """
    if mode not in PAIR_MODES:
        raise ValueError(f"mode must be among {tuple(PAIR_MODES)}")
    if len(section.signals) != 2:
        raise ValueError("this line case needs a pair of traces")
    if gaps is None or spacing is None:
        # Before _short_model, whose plane spacing can fail first on a microstrip pair.
        f_max = np.max(frequencies)
        trial = line3d.extrude(
            section, 2 * PML_CELLS + 1, finest=finest, f_max=f_max, growth=growth
        )
        if not np.all(trial.model.eps_r == trial.model.eps_r.flat[0]):
            raise ValueError(
                "a pair with more than one dielectric needs gaps and a plane spacing (design log, "
                "D-031); without them the pair must lie in one dielectric, such as a stripline"
            )
    short, spacing = _short_model(
        section, frequencies, finest, PAIR_MODES[mode], traces=2, growth=growth, spacing=spacing
    )
    gaps_given = gaps is not None
    if gaps is None:
        gaps = (source_gap(short),)
    source = PML_CELLS + GAP_CELLS
    planes = [source + _cells(gap) + spacing * np.arange(PLANES) for gap in gaps]
    line_model = _extrude(short, max(p[-1] for p in planes) + GAP_CELLS + PML_CELLS, finest)
    if mode == "differential":
        line3d.add_mode_source(line_model, source, voltages=ODD_VOLTAGES)
        traces = (0, 1)
    else:
        line3d.add_mode_source(line_model, source)
        traces = (1,)
    ports = tuple(
        line3d.add_port(line_model, f"port{n}.trace{t}" if gaps_given else f"trace{t}", p, trace=t)
        for n, p in enumerate(planes)
        for t in traces
    )
    return line_model, ports


def pair_mode(
    make_solver, section, frequencies, *, finest, cap, mode, growth=1.2, gaps=None, spacing=None
):
    """Waves of one mode of a symmetric pair of traces, from a source at one end (test T12).

    - "even" and "odd": a half model with a magnetic or an electric wall at x = 0. Zc of the fit
      is Z_even or Z_odd of one trace.
    - "differential": the full model, excited in the odd mode. The fit is that of V1 - V2 and
      (I1 - I2) / 2 (line3d.differential_spectra), so Zc is the differential impedance 2 Z_odd.
      The full grid is the mirror of the half grid, so this must equal twice Zc of the odd half
      model to rounding.

    gaps and spacing are those of pair_mode_model; a pair with more than one dielectric needs both.
    Returns a LineRun with the ports of pair_mode_model and one fit per set of planes, in the order
    of the gaps.
    """
    line_model, ports = pair_mode_model(
        section, frequencies, finest=finest, mode=mode, growth=growth, gaps=gaps, spacing=spacing
    )
    solver = make_solver(line_model.model)
    steps = line3d.run_until_quiet(solver, line_model, cap=cap)
    per_set = 2 if mode == "differential" else 1  # ports at each set of planes
    fits = tuple(
        fit_pair(solver, line_model, ports[n : n + per_set], frequencies)
        for n in range(0, len(ports), per_set)
    )
    return LineRun(line_model, ports, solver, fits, steps)


def fit_pair(solver, line_model, ports, frequencies):
    """The fit of pair_mode on the records of the solver so far: one trace, or V1 - V2."""
    if len(ports) == 1:
        return fit_line(solver, line_model, ports[0], frequencies)
    voltage, current = line3d.differential_spectra(solver, line_model, ports, frequencies)
    port = ports[0]
    return _fit(frequencies, voltage, current, port, port.voltage_z[0], 1, line_model.model.dt)


# ---- plain pieces of line: the board's results ---------------------------------------------------


def line_two_port_model(
    section, frequencies, *, length, finest, excite, symmetry="even", gap=None, growth=1.2
):
    """A plain piece of the line between two ports, with the source of port `excite`.

    The S of `length` of the line itself, rounded to whole cells, for the board's results
    (analysis/phase3_board.py). It is laid out like dielectric_section_model, but nothing is added
    between the faces: the device is the line. Returns (line_model, ports, faces).

    A single trace, or a pair in a half model, "even" or "odd", with the ports on its trace at
    x > 0. A pair must lie in one dielectric, as in pair_mode_model. gap is the distance from each
    source to its planes, in m, source_gap unless given.
    """
    if len(section.signals) == 2:
        if symmetry == "none":
            raise ValueError("a pair is measured in a half model, even or odd")
        f_max = np.max(frequencies)
        one_dielectric(
            line3d.extrude(section, 2 * PML_CELLS + 1, finest=finest, f_max=f_max, growth=growth)
        )
        trace = 1
    else:
        trace = 0
    short, spacing = _short_model(
        section, frequencies, finest, symmetry, traces=trace + 1, growth=growth
    )
    if gap is None:
        gap = source_gap(short)
    sources, before, faces, behind, cells_z = _two_port_layout(
        spacing, gap, _cells(length), DEVICE_GAP_CELLS * line3d.DZ
    )
    line_model = _extrude(short, cells_z, finest)
    line3d.add_mode_source(line_model, sources[excite])
    ports = tuple(
        line3d.add_port(line_model, f"port{n}", p, trace=trace)
        for n, p in enumerate((before, behind))
    )
    return line_model, ports, faces


def line_two_port(
    make_solver,
    section,
    frequencies,
    *,
    length,
    finest,
    cap,
    symmetry="even",
    gap=None,
    growth=1.2,
):
    """S of `length` of a plain line between two ports, from one run per port (two_port).

    S is referred to the Zc of the ports. On a uniform line S11 and S22 are zero and S21 and S12
    are exp(-gamma length), up to what the fits of the ports leave.
    """

    def build(excite):
        return line_two_port_model(
            section,
            frequencies,
            length=length,
            finest=finest,
            excite=excite,
            symmetry=symmetry,
            gap=gap,
            growth=growth,
        )

    return two_port(make_solver, build, frequencies, cap=cap)


def mean_of_fits(fits):
    """gamma, Zc and corrected eps_eff of one uniform line, averaged over several port fits.

    Returns (gamma, zc, eps_eff_corrected, spread), each per frequency; spread is the larger
    relative difference of Zc and of eps_eff of any fit from the mean. On a plain line every port
    sees the same line, so the spread shows how much the ports disagree.
    """
    gamma = np.mean([fit.gamma for fit in fits], axis=0)
    zc = np.mean([fit.zc for fit in fits], axis=0)
    eps_eff = np.mean([fit.eps_eff_corrected for fit in fits], axis=0)
    spread = np.max(
        [
            np.maximum(abs(fit.zc / zc - 1), abs(fit.eps_eff_corrected / eps_eff - 1))
            for fit in fits
        ],
        axis=0,
    )
    return gamma, zc, eps_eff, spread


def static_correction(zc, eps_eff, same_grid, phase1):
    """The published Z0(f) and eps_eff(f) of a run (design log, D-023): (z0, eps_eff).

    Phase 1's extrapolated static values times the run's ratio to Laplace on the grid and in the
    box of the run. same_grid and phase1 are impedance.Line; zc and eps_eff (corrected) come from
    the fits of the run.
    """
    return phase1.z0 * zc / same_grid.z0, phase1.eps_eff * eps_eff / same_grid.eps_eff


def line_s_parameters(frequencies, z0, eps_eff, length, reference):
    """S, referred to `reference` at both ports, of `length` of a line with Z0(f) and eps_eff(f).

    The line of the continuum: gamma = j omega sqrt(eps_eff) / c, without the dispersion of the
    grid, which the corrected eps_eff no longer has (fdtd_theory.corrected_eps_eff).
    """
    omega = 2 * np.pi * np.asarray(frequencies, dtype=float)
    gamma = 1j * omega * np.sqrt(eps_eff) / C0
    return abcd_to_s(line_abcd(gamma, z0, length), reference)
