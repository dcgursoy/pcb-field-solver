"""The FDTD solvers written in C++, with the same interface as the NumPy reference."""

import numpy as np

from pcbfield.fdtd_model import C0
from pcbfield.fdtd_numpy import FIELDS


class CompiledFdtd:
    def __init__(self, model, device, dtype=np.float32):
        """device is "cuda" for the GPU or "cpu" for all cores of the CPU."""
        from pcbfield import _cuda  # only there if the package was built with PCBFIELD_CUDA=ON

        self.dtype = np.dtype(dtype)
        self.shape = model.shape
        self.probes = model.probes
        self.records = {name: [] for name in model.probes}
        suffix = {"float32": "32", "float64": "64"}[self.dtype.name]
        problem = getattr(_cuda, "Problem" + suffix)(model.shape, model.pml_cells, C0 * model.dt)

        for component, (ca, cb) in enumerate(model.e_coefficients().values()):
            problem.set_coefficients(component, ca, cb)
        spacings, absorption = model.spacings(), model.absorption()
        for axis in range(3):
            for kind, letter in enumerate("EH"):
                spacing, layer = spacings[axis][kind], absorption[axis][kind]
                problem.set_axis(letter, axis, 1 / spacing, layer.b, layer.c / spacing)
        for source in model.sources:
            component = FIELDS.index(source.points.field)
            index = self._index(source.points)
            problem.add_source(component, index, source.points.weights, source.waveform)
        for points in model.probes.values():
            problem.add_probe(FIELDS.index(points.field), self._index(points))

        make = {"cpu": _cuda.make_cpu_fdtd, "cuda": _cuda.make_cuda_fdtd}[device]
        self.solver = make(problem)

    def _index(self, points):
        return np.ravel_multi_index((points.i, points.j, points.k), self.shape)

    def run(self, steps):
        self.solver.run(steps)
        for number, (name, points) in enumerate(self.probes.items()):
            samples = self.solver.samples(number).reshape(steps, len(points.weights))
            weighted = samples * points.weights.astype(self.dtype)
            self.records[name].append(weighted.sum(axis=1))

    def probe(self, name):
        """Recorded values, one per time step. Entry n is E at (n + 1) dt or h at (n + 1/2) dt."""
        return np.concatenate([np.zeros(0, self.dtype), *self.records[name]])

    def field(self, name):
        return self.solver.field(FIELDS.index(name)).reshape(self.shape)

    def set_field(self, name, values):
        values = np.broadcast_to(values, self.shape)
        self.solver.set_field(FIELDS.index(name), values)
