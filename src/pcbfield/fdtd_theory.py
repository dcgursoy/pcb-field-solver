"""Analytical results that the FDTD solvers are checked against."""

import numpy as np
from scipy.optimize import brentq

from pcbfield.fdtd_model import C0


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
