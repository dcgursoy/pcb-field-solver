"""Analytical results that the FDTD solvers are checked against."""

import numpy as np
from scipy.optimize import brentq

from pcbfield.fdtd_model import C0, ETA0


def yee_frequency(wave_vector, cell, dt):
    """Frequency in Hz that a plane wave has on a uniform Yee grid (numerical dispersion relation).

    (sin(omega dt / 2) / (c dt))^2 = sum over the axes of (sin(k d / 2) / d)^2
    """
    k, d = np.asarray(wave_vector, dtype=float), np.asarray(cell, dtype=float)
    root = np.sqrt(np.sum((np.sin(k * d / 2) / d) ** 2))
    return np.arcsin(C0 * dt * root) / (np.pi * dt)


def yee_phase_velocity(cells_per_wavelength, direction, courant, dimensions=3):
    """Speed of a plane wave on a grid of cubic cells, relative to c.

    The wavelength is the one on the grid. courant is the time step relative to the largest stable
    one in the given number of dimensions.
    """
    unit = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
    k = 2 * np.pi / cells_per_wavelength  # for cells of size 1
    dt = courant / np.sqrt(dimensions) / C0
    return yee_frequency(k * unit, np.ones(3), dt) * cells_per_wavelength / C0


# ---- lines along z (Phase 3) --------------------------------------------------------------------
#
# A line that does not change along z, on a grid with equal steps dz along z and time steps dt.
# The equations across the line are the same as without the steps; only d/dz and d/dt change.
# For waves exp(j omega t - gamma z) on the grid they become
#
#     d/dz -> -(2/dz) sinh(gamma dz / 2),    d/dt -> j (2/dt) sin(omega dt / 2) = j omega~.
#
# So every relation of the line without the steps holds on the grid with gamma replaced by
# (2/dz) sinh(gamma dz / 2) and omega by omega~. eps below is the effective permittivity of the
# line without the steps but with the same cells across it (eps_r for a homogeneous line).


def yee_line_wavenumber(frequency, eps, dz, dt):
    """Wave number beta in rad/m of a wave exp(j omega t - j beta z) on such a line.

    Without the steps beta = omega sqrt(eps) / c. On the grid

        sin(beta dz / 2) / dz = sqrt(eps) sin(omega dt / 2) / (c dt).

    With eps = 1 this is yee_frequency for a wave along z. For a lossy eps (lossy_permittivity) beta
    is complex with a negative imaginary part, so the wave decays toward +z. gamma = j beta.
    Raises ValueError when beta dz would reach pi (two steps per wavelength). For a complex eps the
    real part of sin(beta dz / 2) is checked, so 4.2 + 0j is refused just like 4.2.
    """
    eps = np.asarray(eps)
    ratio = dz / (C0 * dt) * np.sqrt(eps) * np.sin(np.pi * np.asarray(frequency, dtype=float) * dt)
    if np.any(np.real(ratio) >= 1):
        raise ValueError("the wave is too short for the steps along z: beta dz would reach pi")
    return 2 / dz * np.arcsin(ratio)


def corrected_eps_eff(gamma, frequency, dz, dt):
    """Effective permittivity of the line without the steps, from gamma measured on the grid.

    The inverse of yee_line_wavenumber:

        eps = -(c gamma~ / omega~)^2,   gamma~ = (2/dz) sinh(gamma dz / 2),
                                        omega~ = (2/dt) sin(omega dt / 2).

    gamma is the propagation constant in 1/m of exp(-gamma z), j beta without loss. The plain
    -(c gamma / omega)^2 would be off by ((beta dz)^2 - (omega dt)^2) / 12 relative.

    For a dispersive line (eps depends on frequency) the result is eps of the line without the
    steps at omega~ / (2 pi), which is below the frequency by (omega dt)^2 / 24 relative.
    """
    omega_tilde = 2 / dt * np.sin(np.pi * np.asarray(frequency, dtype=float) * dt)
    gamma_tilde = 2 / dz * np.sinh(np.asarray(gamma) * dz / 2)
    return -((C0 * gamma_tilde / omega_tilde) ** 2)


def lossy_permittivity(eps_r, conductivity, frequency, dt):
    """Complex permittivity that a dielectric with conductivity in S/m has in the solver.

    The solver takes the loss term eta0 s E at the mean of the old and the new E
    (FdtdModel.e_coefficients). For E ~ exp(j omega n dt) its update then reads

        j (omega~ / c) eps_r E + eta0 s cos(omega dt / 2) E = curl h.

    Written like a lossless medium, j (omega~ / c) eps E = curl h, this gives

        eps = eps_r - j s cos(omega dt / 2) / (eps0 omega~),   with eta0 c = 1 / eps0,

    which tends to the usual eps_r - j s / (eps0 omega) for dt -> 0. With it the lossless formulas
    hold for a line filled with such a dielectric, for example yee_line_wavenumber.
    """
    half = np.pi * np.asarray(frequency, dtype=float) * dt  # omega dt / 2
    omega_tilde = 2 / dt * np.sin(half)
    return eps_r - 1j * ETA0 * C0 * conductivity * np.cos(half) / omega_tilde


def discrete_line(eps_nodes, air_capacitance, dz, dt, frequency):
    """V and I of the grid's line along z when its permittivity changes from plane to plane.

    The exact reference for a homogeneous line, such as a stripline, with sections of other
    dielectrics along z. Its field across the line is the same at every plane, so the grid turns it
    into a chain: inductance L dz per step, capacitance C_k dz at plane k, and

        V_(k-1) = V_k + j omega~ L dz I_(k-1/2),     I_(k-1/2) = I_(k+1/2) + j omega~ C_k dz V_k,

    with C_k = eps_nodes[k] air_capacitance and L = 1 / (c^2 air_capacitance). air_capacitance is
    the capacitance per length of the line with air, on the same grid across the line. eps_nodes[k]
    is the permittivity of the edges across the line at plane k. The solver takes the mean of the
    cells around an edge (FdtdModel.e_coefficients), so at a plane between two sections it is the
    mean of their two permittivities. A lossy one comes from lossy_permittivity; eps_nodes may then
    have a column per frequency.

    Behind the last plane the line goes on as it is there, and only a wave toward +z runs on it.
    The chain is solved from there back to plane 0, so it contains no approximation.

    Returns (voltage, current), rows = planes and columns = frequencies, with V = 1 at the last
    plane. voltage[k] is V at plane k, current[k] the current toward +z half a step further, at
    k + 1/2. For a wave sent from the other end, reverse eps_nodes and then the rows of both
    results, and change the sign of the current; its row k then lies at k - 1/2.
    """
    frequency = np.atleast_1d(np.asarray(frequency, dtype=float))
    eps = np.asarray(eps_nodes)
    if eps.ndim == 1:
        eps = eps[:, None]  # the same at every frequency
    omega_tilde = 2 / dt * np.sin(np.pi * frequency * dt)
    inductance = 1 / (C0**2 * air_capacitance)
    capacitance = eps * air_capacitance

    # Behind the last plane only exp(-gamma z) runs, with the grid's gamma and Zc there. Its current
    # half a step after the last plane is V exp(-gamma dz / 2) / Zc.
    gamma = 1j * yee_line_wavenumber(frequency, eps[-1], dz, dt)
    zc = 1 / (C0 * air_capacitance * np.sqrt(eps[-1]))
    voltage = np.empty((len(eps), len(frequency)), dtype=complex)
    current = np.empty_like(voltage)
    voltage[-1] = 1.0
    current[-1] = np.exp(-gamma * dz / 2) / zc
    for k in range(len(eps) - 1, 0, -1):
        current[k - 1] = current[k] + 1j * omega_tilde * dz * capacitance[k] * voltage[k]
        voltage[k - 1] = voltage[k] + 1j * omega_tilde * inductance * dz * current[k - 1]
    return voltage, current


def cpml_reflection(model, frequency):
    """Reflection of a plane wave by the absorbing layer at the upper end of x (amplitude ratio).

    This solves the update equations of the solver itself for fields that vary like
    exp(j omega t), so it contains no run that could be too short. With Ez and h = Hy they become

        D h[i] = S (E[i+1] - E[i]) / dx,   D E[i] = S (h[i] - h[i-1]) / dx,

    where D = 2j sin(omega dt / 2) / (c dt) stands for d/d(ct), h[i] is at i + 1/2, and S is what
    psi = b psi + c d adds to a derivative d. Starting with E = 0 at the wall behind the layer, they
    give E and h one cell after the other, back to the empty space in front of the layer.
    """
    in_h, in_e = model.absorption()[0]
    dx_h, dx_e = model.spacings()[0]
    one_step = np.exp(2j * np.pi * frequency * model.dt)
    stretch_h = 1 + in_h.c / (1 - in_h.b / one_step)
    stretch_e = 1 + in_e.c / (1 - in_e.b / one_step)
    derivative = 2j * np.sin(np.pi * frequency * model.dt) / (C0 * model.dt)

    e, h = 0.0, 1.0
    first = model.cells[0] - model.pml_cells[0] - 2  # two cells in front of the layer
    for i in range(model.cells[0] - 1, first - 1, -1):
        e_right = e
        e = e_right - derivative * h * dx_h[i] / stretch_h[i]
        h = h - derivative * e * dx_e[i] / stretch_e[i]

    # There E = incident exp(-j k x) + reflected exp(+j k x). Two neighboring values give both.
    dx = dx_h[first]
    k = 2 / dx * np.arcsin(dx * abs(derivative) / 2)
    phase = np.exp(-1j * k * dx)
    incident = (e_right - e / phase) / (phase - 1 / phase)
    return abs((e - incident) / incident)


def cavity_frequency(mode, size):
    """Resonance of an empty box with conducting walls: c/2 sqrt((m/a)^2 + (n/b)^2 + (p/d)^2)."""
    return C0 / 2 * np.sqrt(sum((m / length) ** 2 for m, length in zip(mode, size, strict=True)))


def cavity_mode_exists(mode):
    """A mode needs at least two indices that are not zero."""
    return sum(m > 0 for m in mode) >= 2


def filled_cavity_frequency(width, height, fill, eps_r, parallel):
    """Lowest resonance of a cavity whose bottom is covered by a dielectric.

    The cavity is `width` wide in x and `height` high in z, with conducting walls there. The
    dielectric fills it up to z = fill. The field does not depend on y.

    parallel=True: E = Ey is parallel to the surface of the dielectric.
    parallel=False: E has the components Ex and Ez, so it crosses the surface.

    In each region the field varies like sin(k z) or cos(k z) with
    k^2 = eps_r (omega/c)^2 - (pi/width)^2.
    Matching the tangential E and H at the surface gives one equation for omega.
    """
    kx = np.pi / width

    def mismatch(frequency):
        k0 = 2 * np.pi * frequency / C0
        k1 = np.sqrt(complex(eps_r * k0**2 - kx**2))
        k2 = np.sqrt(complex(k0**2 - kx**2))
        a, b = k1 * fill, k2 * (height - fill)
        if parallel:
            value = np.sin(a) * np.cos(b) / k1 + np.cos(a) * np.sin(b) / k2
        else:
            value = k1 / eps_r * np.sin(a) * np.cos(b) + k2 * np.cos(a) * np.sin(b)
        return value.real

    # No mode can be lower than if the dielectric filled the cavity and the field did not vary in z.
    lowest = cavity_frequency((1, 0, 0), (width, 1, 1)) / np.sqrt(eps_r)
    grid = np.linspace(lowest * 1.0001, 4 * np.sqrt(eps_r) * lowest, 4000)
    values = np.array([mismatch(f) for f in grid])
    first = np.flatnonzero(values[:-1] * values[1:] < 0)[0]
    return brentq(mismatch, grid[first], grid[first + 1], xtol=1e-3)
