"""Description of a 3D FDTD problem: grid, materials, boundaries, sources and probes.

This module turns the description into the arrays of numbers that the update equations need. It does
no time stepping. The NumPy and the CUDA solver both take their arrays from here, so any difference
between their results comes from the update equations alone.

The grid
--------
The grid lines x, y, z are the edges of the cells and may be unevenly spaced. The field components
sit at different points of a cell (Yee 1966), so that every difference in the equations is centered:

    Ex at the middle of an edge along x:    (i + 1/2, j, k)         Ey, Ez alike
    Hx at the middle of a face normal to x: (i, j + 1/2, k + 1/2)   Hy, Hz alike

All six arrays have the shape (len(x), len(y), len(z)). Entry [i, j, k] of Ex is the one at
(i + 1/2, j, k). The last entry in x would then lie outside the grid; it is always zero.

Units
-----
Lengths are in m and times in s. Instead of H, the solver stores h = eta0 * H, which has the unit
of E. That removes eps0 and mu0 from the equations,

    dE/d(ct) = curl h / eps_r,    dh/d(ct) = -curl E,

and gives both fields the same unit. It does not make single precision more accurate: rounding
errors are relative, and a constant factor does not change the relative error of a value.
"""

from dataclasses import dataclass

import numpy as np

C0 = 299792458.0  # speed of light in m/s
ETA0 = 376.730313412  # wave impedance of free space in ohm (CODATA 2022)

BOUNDARIES = ("pec", "pmc", "cpml")

# Strength of the absorbing layers (design log, D-011).
# Sigma at the outer surface, times the cell size. The usual rule is 0.8 (m + 1) for sigma growing
# with the depth to the power of m, here 3.
CPML_SIGMA = 3.2
# Alpha at the inner surface, times the thickness of the layer. Below a frequency proportional to
# alpha the layer stops absorbing, so a thinner layer needs higher frequencies.
CPML_ALPHA = 0.03


@dataclass(frozen=True)
class PointSet:
    """Grid points of one field component, with a weight for each."""

    field: str  # "Ex", "Ey", "Ez", "Hx", "Hy" or "Hz"
    i: np.ndarray
    j: np.ndarray
    k: np.ndarray
    weights: np.ndarray


@dataclass(frozen=True)
class Source:
    """Adds weight * waveform[n] to an E component at the end of time step n."""

    points: PointSet
    waveform: np.ndarray


@dataclass(frozen=True)
class Absorption:
    """CPML coefficients along one axis, at the grid lines (for derivatives of h) or between them.

    In the absorbing layer, a derivative d is replaced by d + psi, where psi is updated in every
    time step as psi = b * psi + c * d. Outside of the layer c is zero.
    """

    b: np.ndarray
    c: np.ndarray


class FdtdModel:
    def __init__(self, x, y, z, boundaries="cpml", pml_cells=10, courant=0.99, cpml_alpha=None):
        """Empty space on the grid lines x, y, z.

        boundaries is one name for all six faces, or ((x0, x1), (y0, y1), (z0, z1)) with a name
        each:
        "pec"  perfect electric conductor, tangential E is zero
        "pmc"  perfect magnetic conductor, tangential H is zero; also a symmetry plane
        "cpml" absorbing layer in the outermost `pml_cells` cells of the grid. Make these cells
               equally wide along the axis; a layer of uneven cells reflects more

        courant is the time step as a fraction of the largest stable one. cpml_alpha replaces
        CPML_ALPHA for this model (None keeps it); line models along z use 0 (design log, B-014).
        """
        self.lines = tuple(np.asarray(line, dtype=float) for line in (x, y, z))
        self.widths = tuple(np.diff(line) for line in self.lines)
        self.shape = tuple(len(line) for line in self.lines)
        self.cells = tuple(n - 1 for n in self.shape)
        if min(self.cells) < 1 or any(np.any(width <= 0) for width in self.widths):
            raise ValueError("each axis needs at least two grid lines in increasing order")

        if isinstance(boundaries, str):
            boundaries = ((boundaries,) * 2,) * 3
        self.boundaries = tuple(tuple(pair) for pair in boundaries)
        if any(name not in BOUNDARIES for pair in self.boundaries for name in pair):
            raise ValueError(f"boundaries must be among {BOUNDARIES}")
        if any("cpml" in pair for pair in self.boundaries) and pml_cells < 1:
            raise ValueError("an absorbing layer needs at least one cell")
        # Number of absorbing cells at each end of each axis. An axis without "cpml" has none.
        self.pml_cells = tuple(pml_cells if "cpml" in pair else 0 for pair in self.boundaries)
        self.cpml_alpha = cpml_alpha
        for count, layer in zip(self.cells, self.pml_cells, strict=True):
            if layer and count < 2 * layer + 1:
                raise ValueError("the absorbing layers are thicker than the grid")

        # Courant-Friedrichs-Lewy limit of the Yee scheme for the smallest cell, with eps_r >= 1.
        steepest = np.sqrt(sum(1 / width.min() ** 2 for width in self.widths))
        self.dt = courant / (C0 * steepest)

        self.eps_r = np.ones(self.cells)
        self.conductivity = np.zeros(self.cells)  # S/m
        self.is_pec = {name: np.zeros(self.shape, dtype=bool) for name in ("Ex", "Ey", "Ez")}
        self.sources = []
        self.probes = {}

    # ---- materials -----------------------------------------------------------------------------

    def add_dielectric(self, x, y, z, eps_r, conductivity=0.0):
        """Fill the cells whose centers lie in the box given by (low, high) ranges x, y, z."""
        if eps_r < 1 or conductivity < 0:
            raise ValueError("eps_r must be at least 1 and the conductivity at least 0")
        inside = []
        for line, (low, high) in zip(self.lines, (x, y, z), strict=True):
            centers = (line[:-1] + line[1:]) / 2
            inside.append((centers > low) & (centers < high))
        if not all(np.any(chosen) for chosen in inside):
            raise ValueError("the box contains the center of no cell, so it would change nothing")
        self.eps_r[np.ix_(*inside)] = eps_r
        self.conductivity[np.ix_(*inside)] = conductivity

    def add_conductor(self, x, y, z):
        """Make the box given by (low, high) ranges a perfect electric conductor.

        All edges of the grid that lie in the box or on its surface become conducting. The box may
        have no thickness in one direction, like a thin sheet. Its faces should lie on grid lines.
        """
        tolerance = [1e-6 * width.min() for width in self.widths]
        ranges = list(zip((x, y, z), self.lines, tolerance, strict=True))
        nodes = [(line >= lo - tol) & (line <= hi + tol) for (lo, hi), line, tol in ranges]
        edge_count = 0
        for axis, name in enumerate(("Ex", "Ey", "Ez")):
            inside = list(nodes)
            # An edge along this axis is inside if both of its ends are.
            inside[axis] = np.append(nodes[axis][:-1] & nodes[axis][1:], False)
            self.is_pec[name][np.ix_(*inside)] = True
            edge_count += np.prod([np.count_nonzero(chosen) for chosen in inside])
        if edge_count == 0:
            raise ValueError("the box contains no edge of the grid, so it would conduct nowhere")

    # ---- sources and probes --------------------------------------------------------------------

    def add_source(self, field, index, waveform, weights=1.0):
        """Add weights * waveform[n] to an E component in every time step n.

        index selects the grid points like a NumPy index, for example (5, 4, slice(0, -1)) for a
        line of Ez from the bottom to the top. The -1 leaves out the entry past the end of the grid.
        """
        if field not in ("Ex", "Ey", "Ez"):
            raise ValueError("a source has to act on Ex, Ey or Ez")
        points = self._points(field, index, weights)
        axis = "xyz".index(field[1])
        if np.any((points.i, points.j, points.k)[axis] == self.cells[axis]):
            raise ValueError(f"the last entry of {field} along {field[1]} is outside of the grid")
        self.sources.append(Source(points, np.asarray(waveform, dtype=float)))

    def add_probe(self, name, field, index, weights=1.0):
        """Record the weighted sum of a field component over grid points in every time step."""
        self.probes[name] = self._points(field, index, weights)

    def _points(self, field, index, weights):
        numbers = np.arange(np.prod(self.shape)).reshape(self.shape)[index]
        if np.size(numbers) == 0 or np.size(np.unique(numbers)) != np.size(numbers):
            raise ValueError("the index has to select at least one point, and none of them twice")
        i, j, k = np.unravel_index(np.ravel(numbers), self.shape)
        weights = np.broadcast_to(np.asarray(weights, dtype=float), np.shape(numbers))
        return PointSet(field, i, j, k, np.ravel(weights).copy())

    # ---- arrays for the update equations -------------------------------------------------------

    def spacings(self):
        """Distances that the differences are divided by, per axis: (for H, for E).

        For H: between neighboring grid lines. For E: between neighboring cell centers; at the two
        ends of the axis, from the outermost cell center to the boundary.
        """
        result = []
        for width in self.widths:
            halves = np.concatenate([[0.0], width / 2, [0.0]])
            result.append((width, halves[:-1] + halves[1:]))
        return result

    def e_coefficients(self):
        """Arrays (ca, cb) for each E component: E_new = ca * E_old + cb * curl h.

        With conductivity s, dE/d(ct) = (curl h - eta0 s E) / eps_r. Taking E on the right as the
        mean of its old and new value gives the formulas below. On a perfect conductor both are
        zero, which keeps E at zero.
        """
        result = {}
        for axis, name in enumerate(("Ex", "Ey", "Ez")):
            eps_r = self._average_around_edges(self.eps_r, axis)
            conductivity = self._average_around_edges(self.conductivity, axis)
            loss = ETA0 * conductivity * C0 * self.dt / (2 * eps_r)
            fixed = self.is_pec[name] | self._edges_on_conducting_boundary(axis)
            ca = np.where(fixed, 0.0, (1 - loss) / (1 + loss))
            cb = np.where(fixed, 0.0, C0 * self.dt / eps_r / (1 + loss))
            result[name] = (ca, cb)
        return result

    def _average_around_edges(self, cell_values, axis):
        """Mean of the (up to) four cells around each edge along `axis`, weighted by their area."""
        values = cell_values
        for other in range(3):
            if other == axis:
                continue
            width = self.widths[other].reshape([-1 if n == other else 1 for n in range(3)])
            before = [(1, 0) if n == other else (0, 0) for n in range(3)]
            after = [(0, 1) if n == other else (0, 0) for n in range(3)]
            total = np.pad(values * width, before) + np.pad(values * width, after)
            values = total / (np.pad(width, before) + np.pad(width, after))
        # The entries past the end of the grid belong to no edge. Any value will do for them.
        return np.pad(values, [(0, 1) if n == axis else (0, 0) for n in range(3)], mode="edge")

    def _edges_on_conducting_boundary(self, axis):
        """Edges in a "pec" face or in the outer face of a CPML, and the entries past the end."""
        fixed = np.zeros(self.shape, dtype=bool)
        fixed[_at(axis, -1)] = True
        for other in range(3):
            if other != axis:
                for end, kind in zip((0, -1), self.boundaries[other], strict=True):
                    if kind != "pmc":
                        fixed[_at(other, end)] = True
        return fixed

    def absorption(self):
        """CPML coefficients per axis: (for derivatives of E, for derivatives of h)."""
        result = []
        for axis, line in enumerate(self.lines):
            centers = (line[:-1] + line[1:]) / 2
            result.append((self._absorption_at(centers, axis), self._absorption_at(line, axis)))
        return result

    def _absorption_at(self, points, axis):
        """Convolutional perfectly matched layer (Roden and Gedney 2000).

        Dividing a derivative by s = 1 + sigma / (alpha + j omega eps0) makes waves decay along the
        axis without changing their wave impedance, so nothing is reflected. In the time domain the
        division becomes a convolution with an exponential, which psi carries from step to step.

        On a grid, steps of sigma between the cells do reflect. So sigma grows gradually with the
        depth in the layer. Alpha keeps s finite at low frequencies. That helps with fields that
        decay instead of traveling, but slow waves then pass the layer and come back from the wall
        behind it, so alpha has to be small. Both are multiplied by eta0 here, which makes their
        unit 1/m.
        """
        line, width, layer = self.lines[axis], self.widths[axis], self.pml_cells[axis]
        alpha_times_thickness = CPML_ALPHA if self.cpml_alpha is None else self.cpml_alpha
        sigma, alpha = np.zeros(len(points)), np.zeros(len(points))
        ends = (
            (line[layer] - points, line[layer] - line[0], width[0]),
            (points - line[-1 - layer], line[-1] - line[-1 - layer], width[-1]),
        )
        for kind, (distance, thickness, cell) in zip(self.boundaries[axis], ends, strict=True):
            if kind == "cpml":
                depth = np.clip(distance / thickness, 0, 1)
                sigma += CPML_SIGMA / cell * depth**3
                alpha += np.where(depth > 0, alpha_times_thickness / thickness * (1 - depth), 0)
        b = np.exp(-(sigma + alpha) * C0 * self.dt)
        c = np.divide(sigma * (b - 1), sigma + alpha, np.zeros_like(b), where=sigma > 0)
        return Absorption(b, c)


def _at(axis, position):
    """Index that selects one layer of an array, perpendicular to `axis`."""
    index = [slice(None)] * 3
    index[axis] = position
    return tuple(index)
