"""Finite-difference solution of Laplace's equation on a transmission line cross-section.

Solves div(eps grad phi) = 0 for the potential phi at the grid points. Around every grid point, draw
the box that reaches halfway to its neighbors. Gauss's law says that the flux of eps * E out of that
box is the charge inside, which is zero except on a conductor. The flux through the face between two
neighbors a and b is approximated by

    g * (phi_a - phi_b),   g = eps * (length of the face) / (distance between a and b),

with eps averaged over the length of the face. So the grid acts like a network of capacitors g, and
the equation at each point says that the charges on the capacitors connected to it add up to zero.
"""

import numpy as np
import scipy.sparse
import scipy.sparse.linalg

EPS0 = 8.8541878188e-12  # vacuum permittivity in F/m (CODATA 2022)

FREE = -1  # label of a grid point that is not on a conductor
GROUND = 0  # label of the grounded sides; signal conductor k has the label k + 1


class LaplaceSolver:
    """Factorizes the equations once; then each set of voltages costs little to solve."""

    def __init__(self, section, grid, dielectric=True):
        """With dielectric=False, all layers are replaced by air."""
        self.shape = (len(grid.x), len(grid.y))
        self.conductor_count = len(section.signals)
        self.labels = _label_conductors(section, grid).ravel()
        eps_r = _cell_permittivity(section, grid) if dielectric else 1.0
        self.matrix = _capacitor_network(grid, eps_r)

        self.free = np.flatnonzero(self.labels == FREE)
        self.fixed = np.flatnonzero(self.labels != FREE)
        rows = self.matrix[self.free]
        self.free_to_fixed = rows[:, self.fixed]
        # The matrix is symmetric positive definite, so no pivoting is needed for stability, and an
        # ordering made for symmetric matrices keeps the factors sparse.
        self.factors = scipy.sparse.linalg.splu(
            rows[:, self.free].tocsc(),
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        )

    def potential(self, voltages):
        """Potential at all grid points, indexed [x, y], for the given signal voltages."""
        conductor_voltage = np.concatenate([[0.0], voltages])  # ground first, as in the labels
        phi = np.empty(len(self.labels))
        phi[self.fixed] = conductor_voltage[self.labels[self.fixed]]
        phi[self.free] = self.factors.solve(-self.free_to_fixed @ phi[self.fixed])
        return phi.reshape(self.shape)

    def charges(self, potential):
        """Charge per length on ground and on each signal conductor, in C/m."""
        point_charge = self.matrix @ potential.ravel()
        on_conductor = point_charge[self.fixed]
        return EPS0 * np.bincount(self.labels[self.fixed], weights=on_conductor)

    def capacitance_matrix(self):
        """C[i, j]: charge per length on signal i with 1 V on signal j and 0 V on all others."""
        columns = [self.charges(self.potential(v))[1:] for v in np.eye(self.conductor_count)]
        return np.array(columns).T


def _label_conductors(section, grid):
    labels = np.full((len(grid.x), len(grid.y)), FREE)
    for side, kind in (
        (np.s_[:, 0], section.bottom),
        (np.s_[:, -1], section.top),
        (np.s_[0, :], section.sides),
        (np.s_[-1, :], section.sides),
    ):
        if kind == "ground":
            labels[side] = GROUND

    # A conductor edge can differ from its grid line, because make_grid merges edges that are closer
    # than about 1e-6 cells. The tolerance has to be larger than that, also after refinements.
    tolerance = 1e-4 * min(np.diff(grid.x).min(), np.diff(grid.y).min())
    for k, signal in enumerate(section.signals):
        in_x = (grid.x >= signal.x0 - tolerance) & (grid.x <= signal.x1 + tolerance)
        in_y = (grid.y >= signal.y0 - tolerance) & (grid.y <= signal.y1 + tolerance)
        points = np.ix_(in_x, in_y)
        if labels[points].size == 0:
            raise ValueError(f"no grid point lies on {signal}")
        if np.any(labels[points] != FREE):
            raise ValueError(f"{signal} touches another conductor")
        labels[points] = k + 1
    return labels


def _cell_permittivity(section, grid):
    """Relative permittivity of each grid cell, indexed [x, y]."""
    eps_r = [section.eps_r_at(y) for y in (grid.y[:-1] + grid.y[1:]) / 2]
    return np.tile(eps_r, (len(grid.x) - 1, 1))


def _capacitor_network(grid, eps_r):
    """Sparse matrix that maps the potentials to the charge / eps0 at every grid point."""
    nx, ny = len(grid.x), len(grid.y)
    dx, dy = np.diff(grid.x)[:, None], np.diff(grid.y)[None, :]
    eps_r = np.broadcast_to(eps_r, (nx - 1, ny - 1))

    # Every cell contributes half a face to the capacitors along each of its four sides.
    along_x = np.zeros((nx - 1, ny))
    along_x[:, :-1] += eps_r * dy / 2 / dx
    along_x[:, 1:] += eps_r * dy / 2 / dx
    along_y = np.zeros((nx, ny - 1))
    along_y[:-1, :] += eps_r * dx / 2 / dy
    along_y[1:, :] += eps_r * dx / 2 / dy

    point = np.arange(nx * ny).reshape(nx, ny)
    a = np.concatenate([point[:-1, :].ravel(), point[:, :-1].ravel()])
    b = np.concatenate([point[1:, :].ravel(), point[:, 1:].ravel()])
    g = np.concatenate([along_x.ravel(), along_y.ravel()])

    # A capacitor g between a and b puts the charge g * (phi_a - phi_b) on a and the opposite on b.
    rows = np.concatenate([a, b, a, b])
    columns = np.concatenate([a, b, b, a])
    values = np.concatenate([g, g, -g, -g])
    return scipy.sparse.csr_matrix((values, (rows, columns)), shape=(nx * ny, nx * ny))
