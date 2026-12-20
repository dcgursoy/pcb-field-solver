"""The FDTD solvers written in C++, with the same interface as the NumPy reference."""

import numpy as np

from pcbfield.fdtd_model import C0
from pcbfield.fdtd_numpy import FIELDS

MAX_MATERIALS = 256  # as many as one byte can tell apart
# The options in cuda/fdtd.h that the C++ solver has too: those that change the arrays. The others
# are about launches and blocks.
CPU_OPTIONS = {"material_table", "mixed_precision", "pad_rows", "one_kernel"}


class CompiledProblem:
    """The arrays of a model in one precision, in the form that the C++ code takes.

    Any number of solvers can be made from them. So a comparison of solvers computes them only once,
    and all solvers get the same numbers. Later changes to the model have no effect.
    """

    def __init__(self, model, dtype=np.float32):
        from pcbfield import _cuda  # only there if the package was built with PCBFIELD_CUDA=ON

        self.model = model
        self.dtype = np.dtype(dtype)
        self.probes = dict(model.probes)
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
            index = _index(source.points, model.shape)
            problem.add_source(component, index, source.points.weights, source.waveform)
        for points in model.probes.values():
            problem.add_probe(FIELDS.index(points.field), _index(points, model.shape))
        self.arrays = problem
        self.has_material_table = False

    def add_material_table(self):
        """Describe ca and cb once more: a list of their different pairs, and for each point a byte.

        A solver with material_table=True needs it. It takes seconds on a large grid, so it is only
        made then. It comes from the arrays in here and not from the model, because all solvers of a
        problem have to get the same numbers.
        """
        if self.has_material_table:
            return

        def pairs(component):
            # As complex numbers, because np.unique is slow on pairs of numbers.
            ca, cb = self.arrays.coefficients(component)
            return ca + 1j * cb

        different = np.unique(np.concatenate([np.unique(pairs(a)) for a in range(3)]))
        if len(different) > MAX_MATERIALS:
            raise ValueError(
                f"the model has {len(different)} different pairs (ca, cb), but a material table "
                f"can only hold {MAX_MATERIALS}. Use the plain arrays: material_table=False"
            )
        numbers = [np.searchsorted(different, pairs(a)).astype(np.uint8) for a in range(3)]
        self.arrays.set_material_table(different.real, different.imag, numbers)
        self.has_material_table = True


def _index(points, shape):
    return np.ravel_multi_index((points.i, points.j, points.k), shape)


class CompiledFdtd:
    def __init__(self, model, device, dtype=np.float32, problem=None, **options):
        """device is "cuda" for the GPU or "cpu" for all cores of the CPU.

        problem is CompiledProblem(model, dtype) if it already exists.
        options are those of CudaOptions in cuda/fdtd.h, for example slab=4. "cpu" has only those in
        CPU_OPTIONS. mixed_precision=True excludes material_table=True and one_kernel=True.
        """
        from pcbfield import _cuda

        if problem is None:
            problem = CompiledProblem(model, dtype)
        elif problem.model is not model or problem.dtype != np.dtype(dtype):
            raise ValueError("the problem belongs to another model or another precision")
        self.dtype = problem.dtype
        self.shape = model.shape
        self.probes = problem.probes
        self.records = {name: [] for name in self.probes}
        material_table = options.get("material_table", False)
        mixed_precision = options.get("mixed_precision", False)
        if material_table and not mixed_precision:  # with both, the solver raises the error
            problem.add_material_table()
        if device == "cuda":
            cuda_options = _cuda.CudaOptions()
            for name, value in options.items():
                setattr(cuda_options, name, value)  # AttributeError if there is no such option
            self.solver = _cuda.make_cuda_fdtd(problem.arrays, cuda_options)
        elif device == "cpu":
            if unknown := options.keys() - CPU_OPTIONS:
                raise TypeError(f"the CPU solver has no option {', '.join(sorted(unknown))}")
            self.solver = _cuda.make_cpu_fdtd(problem.arrays, **options)
        else:
            raise ValueError(f"unknown device {device!r}")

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

    def device_bytes(self):
        """Bytes of the solver's arrays by what they hold, counted from their lengths.

        "records" belongs to the last run, the others do not change after the solver is made.
        """
        return self.solver.device_bytes()

    def launches(self):
        """The launches that update the fields in one time step, see Launch in cuda/fdtd.h.

        An empty list on the CPU.
        """
        return self.solver.launches()

    def probe_launches(self):
        """How many kernel launches recorded the probes during the last run. 0 on the CPU."""
        return self.solver.probe_launches()

    def materials(self):
        """How many pairs the solver's material table has, 0 if it uses the arrays ca and cb."""
        return self.solver.materials()

    def mixed_precision(self):
        """Whether the solver keeps ca and cb in single, with its fields in double."""
        return self.solver.mixed_precision()

    def shared_memory(self):
        """Whether the solver copies E into shared memory to update h. Never on the CPU."""
        return self.solver.shared_memory()

    def pad_rows(self):
        """Whether the solver keeps rows along z that start on a multiple of 32 points.

        field() and probe() give the same numbers either way.
        """
        return self.solver.pad_rows()

    def one_kernel(self):
        """Whether the solver updates h and E of a point together, out of place."""
        return self.solver.one_kernel()
