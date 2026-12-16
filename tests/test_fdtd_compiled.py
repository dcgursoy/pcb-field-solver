"""The C++ and CUDA solvers against the NumPy reference, on problems that use every feature.

The CPU solver uses the same update functions as the CUDA kernels (cuda/fdtd_update.h). So most
mistakes in the arithmetic show up here even without a GPU.
"""

import numpy as np
import pytest

from pcbfield import fdtd_cases
from pcbfield.fdtd_compiled import CompiledFdtd, CompiledProblem
from pcbfield.fdtd_numpy import FIELDS, NumpyFdtd

# Allowed difference relative to the largest value, after 200 steps. The GPU rounds a multiplication
# and an addition once where the CPU rounds twice, so the results cannot be identical.
TOLERANCE = {np.float32: 2e-5, np.float64: 5e-14}

BOUNDARIES = {
    "cpml": "cpml",
    "pec": "pec",
    "pmc": "pmc",
    "mixed": (("cpml", "pmc"), ("pec", "cpml"), ("pmc", "pec")),
}

# Options of the CUDA solver that do not change the results. The grid of busy_model
# has 22 planes along x, so the last slab of 3, 4 or 16 is cut short, and slabs end inside layers.
LAUNCH_OPTIONS = [
    {"block_z": 64, "block_y": 4},
    {"block_z": 128, "block_y": 1},
    {"block_z": 1, "block_y": 128},
    {"block_z": 32, "block_y": 8},
    {"slab": 1},
    {"slab": 2},
    {"slab": 4},
    {"slab": 16},
    {"slab": 3, "block_z": 1, "block_y": 128},
    {"join_probes": True},
    {"join_probes": True, "slab": 4},
]


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def device(request):
    request.getfixturevalue("gpu" if request.param == "cuda" else "cuda_module")
    return request.param


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("boundaries", BOUNDARIES)
def test_solver_matches_numpy(device, boundaries, dtype):
    model = fdtd_cases.busy_model(BOUNDARIES[boundaries])
    reference, solver = NumpyFdtd(model, dtype), CompiledFdtd(model, device, dtype)
    for s in (reference, solver):
        fdtd_cases.start_from_noise(s, model)
        s.run(80)
        s.run(120)  # continuing must not restart the sources or forget the absorbing layers

    scale = max(np.abs(reference.field(name)).max() for name in FIELDS)
    for name in FIELDS:
        assert solver.field(name).dtype == dtype
        difference = np.abs(solver.field(name) - reference.field(name)).max()
        assert difference <= TOLERANCE[dtype] * scale, name
    for name in model.probes:
        expected = reference.probe(name)
        assert expected.shape == (200,)
        difference = np.abs(solver.probe(name) - expected).max()
        assert difference <= 10 * TOLERANCE[dtype] * np.abs(expected).max(), name


def as_tuples(launches):
    return [(launch.first, tuple(launch.grid), tuple(launch.block)) for launch in launches]


def test_launches_of_one_step(cuda_module):
    """Blocks along z, y, x and points per block along z, y, x, for 22 x 18 x 20 points."""

    def launches(**options):
        cuda_options = cuda_module.CudaOptions()
        for name, value in options.items():
            setattr(cuda_options, name, value)
        return as_tuples(cuda_module.make_launches((22, 18, 20), cuda_options))

    assert launches() == [(0, (1, 5, 22), (32, 4, 1))]
    assert launches(block_z=1, block_y=128) == [(0, (20, 1, 22), (1, 128, 1))]
    assert launches(block_z=128, block_y=1) == [(0, (1, 18, 22), (128, 1, 1))]
    assert launches(block_z=10, block_y=6) == [(0, (2, 3, 22), (10, 6, 1))]  # fits exactly
    assert launches(slab=8) == [
        (0, (1, 5, 8), (32, 4, 1)),
        (8, (1, 5, 8), (32, 4, 1)),
        (16, (1, 5, 6), (32, 4, 1)),
    ]
    assert [first for first, _, _ in launches(slab=1)] == list(range(22))
    assert launches(slab=11) == [(0, (1, 5, 11), (32, 4, 1)), (11, (1, 5, 11), (32, 4, 1))]
    assert launches(slab=22) == launches(slab=1000) == launches()


@pytest.mark.cuda
@pytest.mark.parametrize(
    "steps",
    [
        pytest.param((10, 10), id="short"),
        pytest.param((400, 600), id="full", marks=pytest.mark.many_launches),
    ],
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("boundaries", BOUNDARIES)
def test_launch_options_do_not_change_the_result(gpu, boundaries, dtype, steps):
    """T30b: every operation gets the same operands as in the plain version, so nothing may differ.

    T30a for the plain version comes first. Otherwise kernels that do nothing would pass. And each
    solver has to say that it launches what was asked for. Otherwise one that ignores its options
    would pass, and a benchmark would compare the plain version with itself.

    The probes of busy_model cover all six fields with 5 points each. The two added here have other
    numbers of points, so that mixed up columns show. One shares points with the probe "Ez", the
    other one needs two blocks of 128 threads.
    """
    model = fdtd_cases.busy_model(BOUNDARIES[boundaries])
    model.add_probe("shared points", "Ez", (slice(9, 12), 8, 9), weights=[1, 2, 4])
    plane = np.arange(22 * 10).reshape(22, 10)
    model.add_probe("plane", "Hy", (slice(None), slice(4, 14), 9), weights=plane)
    problem = CompiledProblem(model, dtype)

    def run(solver):
        fdtd_cases.start_from_noise(solver, model)
        for count in steps:
            solver.run(count)
        return solver

    reference = run(NumpyFdtd(model, dtype))
    plain = run(CompiledFdtd(model, "cuda", dtype, problem=problem))
    limit = {np.float32: 1e-4, np.float64: 1e-12}[dtype]
    scale = max(np.abs(reference.field(name)).max() for name in FIELDS)
    for name in FIELDS:
        difference = np.abs(plain.field(name) - reference.field(name)).max()
        assert difference <= limit * scale, name
    for name in model.probes:
        expected = reference.probe(name)
        difference = np.abs(plain.probe(name) - expected).max()
        assert difference <= limit * np.abs(expected).max(), name

    for options in LAUNCH_OPTIONS:
        solver = run(CompiledFdtd(model, "cuda", dtype, problem=problem, **options))
        launches = as_tuples(solver.launches())
        block = (options.get("block_z", 32), options.get("block_y", 4), 1)
        assert {launch[2] for launch in launches} == {block}, options
        assert launches[0][1][2] == options.get("slab", model.shape[0]), options
        launches_per_step = 1 if options.get("join_probes") else len(model.probes)
        assert solver.probe_launches() == launches_per_step * steps[-1], options
        for name in FIELDS:
            np.testing.assert_array_equal(solver.field(name), plain.field(name), str(options))
        for name in model.probes:
            np.testing.assert_array_equal(solver.probe(name), plain.probe(name), str(options))


@pytest.mark.cuda
def test_joined_probes(gpu):
    """Their memory, and that a model without probes does not launch a kernel for nothing."""
    model = fdtd_cases.busy_model()
    plain, joined = (CompiledFdtd(model, "cuda", join_probes=join) for join in (False, True))
    for count in (3, 2):
        plain.run(count)
        joined.run(count)
        expected = plain.device_bytes()
        expected["probes"] *= 2  # 4 more bytes per point, for the number of its field
        assert joined.device_bytes() == expected
    model.probes.clear()
    without = CompiledFdtd(model, "cuda", join_probes=True)
    without.run(5)
    assert without.probe_launches() == 0
    np.testing.assert_array_equal(without.field("Ez"), plain.field("Ez"))


def test_options_that_make_no_sense_are_refused(cuda_module):
    """Without an error, a benchmark would compare the plain version with itself and not notice."""
    model = fdtd_cases.busy_model()
    with pytest.raises(AttributeError, match="slabs"):
        CompiledFdtd(model, "cuda", slabs=4)
    with pytest.raises(TypeError, match="slab"):
        CompiledFdtd(model, "cpu", slab=4)
    for options in ({"block_z": 0}, {"block_y": -1}, {"block_z": 1, "block_y": 1025}):
        with pytest.raises(ValueError, match="block"):
            CompiledFdtd(model, "cuda", **options)
    with pytest.raises(ValueError, match="block"):
        CompiledFdtd(model, "cuda", block_z=64, block_y=32)
    with pytest.raises(ValueError, match="slab"):
        CompiledFdtd(model, "cuda", slab=-1)
    with pytest.raises(ValueError, match="gpu"):
        CompiledFdtd(model, "gpu")


def test_every_feature_of_the_busy_model_matters():
    """If a feature had no effect on the result, the comparison above would not test it."""

    def final_field(change):
        model = fdtd_cases.busy_model()
        change(model)
        solver = NumpyFdtd(model)
        solver.run(200)
        return solver.field("Ez")

    def clear_conductors(model):
        for mask in model.is_pec.values():
            mask[:] = False

    def no_change(model):
        pass

    changes = [
        lambda model: model.conductivity.fill(0),
        lambda model: model.eps_r.fill(1),
        clear_conductors,
        lambda model: model.sources.pop(0),
        lambda model: model.sources.pop(1),
    ]
    original = final_field(no_change)
    for change in changes:
        assert np.abs(final_field(change) - original).max() > 1e-3 * np.abs(original).max()


@pytest.mark.parametrize("shape", [(2, 2, 2), (3, 34, 5), (33, 5, 66)])
def test_grid_sizes_around_the_block_size(device, shape):
    """The kernels work on blocks of 32 x 4 points, which rarely fit the grid exactly."""
    from pcbfield.fdtd_model import FdtdModel

    model = FdtdModel(*(np.arange(n) * 1e-3 for n in shape), boundaries="pmc")
    reference, solver = NumpyFdtd(model), CompiledFdtd(model, device, np.float64)
    for s in (reference, solver):
        fdtd_cases.start_from_noise(s, model)
        s.run(20)
    for name in FIELDS:
        np.testing.assert_allclose(solver.field(name), reference.field(name), atol=1e-12)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_solvers_of_one_problem_do_not_affect_each_other(device, dtype):
    """Benchmarks compare solvers made from one problem. Each has to behave as if it were alone."""
    model = fdtd_cases.busy_model()
    problem = CompiledProblem(model, dtype)
    first, second = (CompiledFdtd(model, device, dtype, problem=problem) for _ in range(2))
    for solver, seed in ((first, 2), (second, 3)):
        fdtd_cases.start_from_noise(solver, model, seed)
    first.run(30)
    second.run(40)
    first.run(10)
    late = CompiledFdtd(model, device, dtype, problem=problem)  # after the others have run
    fdtd_cases.start_from_noise(late, model, seed=2)
    late.run(40)

    for solver, seed in ((first, 2), (second, 3), (late, 2)):
        alone = CompiledFdtd(model, device, dtype)
        fdtd_cases.start_from_noise(alone, model, seed)
        alone.run(40)
        for name in FIELDS:
            np.testing.assert_array_equal(solver.field(name), alone.field(name))
        for name in model.probes:
            np.testing.assert_array_equal(solver.probe(name), alone.probe(name))


def test_solver_uses_the_arrays_of_the_given_problem(cuda_module):
    """If the model were converted again, the new permittivity would change the fields."""
    model = fdtd_cases.busy_model()
    problem = CompiledProblem(model, np.float64)
    expected = CompiledFdtd(model, "cpu", np.float64)
    model.eps_r[:] = 2.0
    solver = CompiledFdtd(model, "cpu", np.float64, problem=problem)
    changed = CompiledFdtd(model, "cpu", np.float64)
    for s in (expected, solver, changed):
        s.run(40)
    np.testing.assert_array_equal(solver.field("Ez"), expected.field("Ez"))
    assert not np.array_equal(changed.field("Ez"), expected.field("Ez"))


def test_problem_of_another_model_or_precision_is_refused(cuda_module):
    model, other = fdtd_cases.busy_model(), fdtd_cases.busy_model()
    problem = CompiledProblem(model, np.float64)
    with pytest.raises(ValueError, match="another"):
        CompiledFdtd(other, "cpu", np.float64, problem=problem)
    with pytest.raises(ValueError, match="another"):
        CompiledFdtd(model, "cpu", np.float32, problem=problem)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_counted_bytes(device, dtype):
    model = fdtd_cases.busy_model(BOUNDARIES["mixed"])  # layers of 5 cells along x and y, not z
    solver = CompiledFdtd(model, device, dtype)
    real = np.dtype(dtype).itemsize
    nx, ny, nz = model.shape
    points = nx * ny * nz
    expected = {
        "fields": 6 * points * real,
        # ca and cb per E component; three factors at every grid line and between the lines
        "coefficients": (6 * points + 3 * sum(2 * n - 1 for n in model.shape)) * real,
        # per axis, two components of E and two of h have a derivative along it
        "psi": 4 * 2 * 5 * (ny * nz + nx * nz) * real,
        "sources": (5 + 1) * (4 + real),  # an index of 4 bytes and a weight per point
        "probes": 7 * 5 * 4,
        "records": 0,
    }
    assert solver.device_bytes() == expected
    solver.run(3)
    solver.run(2)
    assert solver.device_bytes() == expected | {"records": 2 * 7 * 5 * real}  # the last run only


@pytest.mark.cuda
def test_counted_bytes_are_what_the_gpu_hands_out(gpu):
    """The arrays are 16 MiB each, so it hardly matters how the driver rounds up the small ones."""
    from pcbfield.fdtd_model import FdtdModel

    model = FdtdModel(*[np.arange(128) * 1e-3] * 3, boundaries="pec")
    problem = CompiledProblem(model, np.float64)
    before = gpu.free_device_bytes()
    solver = CompiledFdtd(model, "cuda", np.float64, problem=problem)
    measured = before - gpu.free_device_bytes()
    assert measured == pytest.approx(sum(solver.device_bytes().values()), rel=0.05)
