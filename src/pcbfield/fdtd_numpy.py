"""Reference FDTD solver in NumPy: simple and slow. The CUDA solver is tested against it.

Every time step does

    h = h - c dt * curl E          h now belongs to a time half a step after E
    E = ca * E + cb * curl h       E now belongs to a time half a step after h
"""

import numpy as np

from pcbfield.fdtd_model import C0

AXES = "xyz"
FIELDS = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")


class NumpyFdtd:
    def __init__(self, model, dtype=np.float64):
        self.dtype = np.dtype(dtype)
        self.shape = model.shape
        self.fields = {name: np.zeros(self.shape, self.dtype) for name in FIELDS}
        self.step_count = 0
        self.records = {name: [] for name in model.probes}

        self.c_dt = self.dtype.type(C0 * model.dt)
        self.e_coefficients = {
            name: (ca.astype(self.dtype), cb.astype(self.dtype))
            for name, (ca, cb) in model.e_coefficients().items()
        }
        # Copies, so that later changes to the model have no effect, as in the compiled solvers.
        self.sources = list(model.sources)
        self.probes = dict(model.probes)
        self.derivatives = {}
        spacings, absorption = model.spacings(), model.absorption()
        for axis in range(3):
            for kind, (letter, difference) in enumerate((("E", _forward), ("H", _backward))):
                for component in range(3):
                    if component != axis:
                        self.derivatives[letter + AXES[component], axis] = _Derivative(
                            difference,
                            axis,
                            spacings[axis][kind],
                            absorption[axis][kind],
                            model.pml_cells[axis],
                            self.shape,
                            self.dtype,
                        )

    def run(self, steps):
        for _ in range(steps):
            self._update_h()
            self._update_e()
            self._apply_sources()
            self._record_probes()
            self.step_count += 1

    def probe(self, name):
        """Recorded values, one per time step. Entry n is E at (n + 1) dt or h at (n + 1/2) dt."""
        return np.array(self.records[name], dtype=self.dtype)

    def field(self, name):
        return self.fields[name].copy()

    def set_field(self, name, values):
        self.fields[name][...] = values

    def _update_h(self):
        for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            curl = self._derivative("E", c, b) - self._derivative("E", b, c)
            self.fields["H" + AXES[a]] -= self.c_dt * curl

    def _update_e(self):
        for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            curl = self._derivative("H", c, b) - self._derivative("H", b, c)
            name = "E" + AXES[a]
            ca, cb = self.e_coefficients[name]
            self.fields[name] = ca * self.fields[name] + cb * curl

    def _derivative(self, letter, component, axis):
        name = letter + AXES[component]
        return self.derivatives[name, axis](self.fields[name])

    def _apply_sources(self):
        for source in self.sources:
            if self.step_count < len(source.waveform):
                p = source.points
                amplitude = self.dtype.type(source.waveform[self.step_count])
                self.fields[p.field][p.i, p.j, p.k] += p.weights.astype(self.dtype) * amplitude

    def _record_probes(self):
        for name, p in self.probes.items():
            values = self.fields[p.field][p.i, p.j, p.k]
            self.records[name].append(np.sum(p.weights.astype(self.dtype) * values))


class _Derivative:
    """Derivative of one field component along one axis, modified in the absorbing layers."""

    def __init__(self, difference, axis, spacing, absorption, pml_cells, shape, dtype):
        self.difference = difference
        self.axis = axis
        along_axis = [-1 if n == axis else 1 for n in range(3)]
        self.factor = (1 / spacing).astype(dtype).reshape(along_axis)
        # The layer at each end of the axis: where it is, its coefficients, and its psi.
        self.layers = []
        if pml_cells:
            end = len(spacing)
            for part in (slice(0, pml_cells), slice(end - pml_cells, end)):
                where = [slice(None)] * 3
                where[axis] = part
                b = absorption.b[part].astype(dtype).reshape(along_axis)
                # psi = b * psi + c * difference / spacing
                c = (absorption.c[part] / spacing[part]).astype(dtype).reshape(along_axis)
                psi_shape = list(shape)
                psi_shape[axis] = pml_cells
                self.layers.append((tuple(where), b, c, np.zeros(psi_shape, dtype)))

    def __call__(self, field):
        difference = self.difference(field, self.axis)
        result = np.zeros_like(field)
        valid = [slice(None)] * 3
        valid[self.axis] = slice(0, difference.shape[self.axis])
        result[tuple(valid)] = difference * self.factor
        for where, b, c, psi in self.layers:
            psi *= b
            psi += c * difference[where]
            result[where] += psi
        return result


def _forward(field, axis):
    """Differences between neighbors. There is one fewer than there are points."""
    return np.diff(field, axis=axis)


def _backward(field, axis):
    """Differences to the previous point, with zeros beyond both ends of the axis.

    The last entry of h along the axis lies outside the grid and is zero, so it serves as the zero
    beyond the upper end. Zero tangential h at the boundary is what makes it a magnetic conductor.
    """
    zero = field.dtype.type(0)  # a plain 0 would turn single into double precision
    return np.diff(field, axis=axis, prepend=zero)
