"""Impedance and effective permittivity from the capacitance with and without the dielectric.

For a lossless line whose field is transverse (TEM), the wave speed is v = 1 / sqrt(L C) and the
impedance is Z0 = sqrt(L / C). Dielectrics do not affect the magnetic field, so L is the same with
all dielectrics replaced by air. Then the wave speed is c, so L = 1 / (c^2 C_air). Hence

    Z0 = 1 / (c sqrt(C C_air)),   eps_eff = (c / v)^2 = C / C_air.

With more than one dielectric, as in a microstrip, the field is only nearly transverse, and these
are the values at low frequency. Conductors are perfect: current flows on their surface only.
"""

from dataclasses import dataclass

import numpy as np

from pcbfield.grid import make_grid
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


def error_order(section, dielectric=True):
    """Power p of the cell size d in the largest part, d^p, of the error of the capacitance.

    At a sharp edge of a conductor the potential varies like r^a with the distance r, where a < 1.
    So the field is infinite there, and the error of the capacitance shrinks only like d^(2a).

    - Edge of an infinitely thin strip: a = 1/2, so p = 1.
    - Right-angled corner: a follows from matching the potentials r^a sin(a * angle) in the two
      regions around it, the half plane above or below the trace and the quarter plane beside it:
      tan(a pi / 2)^2 = 1 + 2 eps_beside / eps_half_plane. In a single dielectric a = 2/3, p = 4/3.

    The worst corner decides.
    """
    orders = []
    for signal in section.signals:
        thickness = signal.y1 - signal.y0
        if thickness == 0:
            orders.append(1.0)
            continue
        step = 1e-6 * thickness
        for corner, outward in ((signal.y0, -step), (signal.y1, step)):
            ratio = 1.0
            if dielectric:
                ratio = section.eps_r_at(corner - outward) / section.eps_r_at(corner + outward)
            orders.append(4 / np.pi * np.arctan(np.sqrt(1 + 2 * ratio)))
    return min(orders)


def extrapolate(coarse, medium, fine, order):
    """Estimate the result for cells of size zero from three grids, each twice as fine as the last.

    Assumes result = limit + A d^order + B d^2 for the cell size d: the error from the sharp edges
    and the ordinary error of central differences. Two grids remove one term, three remove both.
    """
    factor = 2**order
    without_edge_error_1 = (factor * medium - coarse) / (factor - 1)
    without_edge_error_2 = (factor * fine - medium) / (factor - 1)
    return (4 * without_edge_error_2 - without_edge_error_1) / 3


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


def _solve_modes(section, grid):
    grid = grid or make_grid(section)
    grids = [grid, grid.refined(), grid.refined().refined()]
    results = [mode_capacitances(section, g) for g in grids]
    orders = np.array([error_order(section), error_order(section, dielectric=False)])
    return [line_from_capacitance(c, c_air) for c, c_air in extrapolate(*results, orders)]


def solve_line(section, grid=None):
    """Impedance and effective permittivity of a single trace.

    Solves on the given grid and two refinements of it, and extrapolates the capacitances to cells
    of size zero. The default is the grid from make_grid.
    """
    if len(section.signals) != 1:
        raise ValueError("solve_line needs one trace; use solve_pair for a pair")
    (line,) = _solve_modes(section, grid)
    return line


def solve_pair(section, grid=None):
    """Even and odd mode of a symmetric pair of traces, computed like solve_line."""
    if len(section.signals) != 2:
        raise ValueError("solve_pair needs two traces; use solve_line for one")
    even, odd = _solve_modes(section, grid)
    return Pair(even=even, odd=odd)
