"""Impedance and effective permittivity from the capacitance with and without the dielectric.

For a lossless line whose field is transverse (TEM), the wave speed is v = 1 / sqrt(L C) and the
impedance is Z0 = sqrt(L / C). Dielectrics do not affect the magnetic field, so L is the same with
all dielectrics replaced by air; and then the wave speed is c, which gives L = 1 / (c^2 C_air). Hence

    Z0 = 1 / (c sqrt(C C_air)),   eps_eff = (c / v)^2 = C / C_air.

With more than one dielectric, as in a microstrip, the field is only nearly transverse, and these
are the values at low frequency. Conductors are perfect: current flows on their surface only.
"""

from dataclasses import dataclass

import numpy as np

from pcbfield.laplace import LaplaceSolver

C0 = 299792458.0  # speed of light in m/s


@dataclass(frozen=True)
class Line:
    z0: float  # ohm
    eps_eff: float


@dataclass(frozen=True)
class Pair:
    """A symmetric pair. Even mode: both traces at +V. Odd mode: one at +V, the other at -V."""

    even: Line
    odd: Line

    @property
    def z_differential(self):
        """Voltage between the traces is 2 V, at the current of one trace."""
        return 2 * self.odd.z0

    @property
    def z_common(self):
        """Voltage is V, at the current of both traces."""
        return self.even.z0 / 2


def line_from_capacitance(c, c_air):
    return Line(z0=1 / (C0 * np.sqrt(c * c_air)), eps_eff=c / c_air)


def extrapolate(coarse, medium, fine):
    """Limit of results from three grids, each with half the cell size of the one before.

    If the error shrinks by the same factor r from grid to grid, the differences between the results
    do so too, and the error left on the finest grid is (fine - medium) * r / (1 - r).
    Returns the limit and the order of convergence p, where r = 1 / 2^p.
    """
    if fine == medium:
        return fine, np.inf
    r = (fine - medium) / (medium - coarse)
    if not 0 < r < 1:
        raise ValueError("the results do not converge steadily; start from a finer grid")
    return fine + (fine - medium) * r / (1 - r), -np.log2(r)


def mode_capacitances(section, grid):
    """Capacitance per length of each mode, as rows of (with dielectric, all air).

    One trace has one mode. A symmetric pair has two: even, then odd.
    """
    columns = []
    for dielectric in (True, False):
        c = LaplaceSolver(section, grid, dielectric).capacitance_matrix()
        if len(c) == 1:
            columns.append([c[0, 0]])
        elif len(c) == 2 and np.isclose(c[0, 0], c[1, 1], rtol=1e-6, atol=0):
            # Charge on one trace for (+1 V, +1 V) and for (+1 V, -1 V); c[0, 1] is negative.
            columns.append([c[0, 0] + c[0, 1], c[0, 0] - c[0, 1]])
        else:
            raise ValueError("expected one trace or a symmetric pair of traces")
    return np.array(columns).T


def _solve_modes(section, grid, extrapolated):
    if not extrapolated:
        return [line_from_capacitance(*mode) for mode in mode_capacitances(section, grid)]
    grids = [grid, grid.refined(), grid.refined().refined()]
    coarse, medium, fine = (mode_capacitances(section, g) for g in grids)
    return [
        line_from_capacitance(*(extrapolate(*c)[0] for c in zip(*mode, strict=True)))
        for mode in zip(coarse, medium, fine, strict=True)
    ]


def solve_line(section, grid, extrapolated=True):
    """Impedance and effective permittivity of a single trace.

    By default, solves on the given grid and two refinements of it and extrapolates the capacitances
    to cells of size zero. With extrapolated=False, uses the given grid only.
    """
    (line,) = _solve_modes(section, grid, extrapolated)
    return line


def solve_pair(section, grid, extrapolated=True):
    """Even and odd mode of a symmetric pair of traces; `extrapolated` is as for solve_line."""
    even, odd = _solve_modes(section, grid, extrapolated)
    return Pair(even=even, odd=odd)
