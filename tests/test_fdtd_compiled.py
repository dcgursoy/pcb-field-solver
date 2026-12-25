"""The C++ and CUDA solvers against the NumPy reference, on problems that use every feature.

The CPU solver uses the same update functions as the CUDA kernels (cuda/fdtd_update.h). So most
mistakes in the arithmetic show up here even without a GPU.
"""

import sys

import numpy as np
import pytest

from pcbfield import fdtd_cases
from pcbfield.fdtd_cases import BOUNDARIES, LAUNCH_OPTIONS, TABLE_OPTIONS
from pcbfield.fdtd_compiled import PLAIN, CompiledFdtd, CompiledProblem
from pcbfield.fdtd_numpy import FIELDS, NumpyFdtd

# Allowed difference relative to the largest value, after 200 steps. The GPU rounds a multiplication
# and an addition once where the CPU rounds twice, so the results cannot be identical.
TOLERANCE = {np.float32: 2e-5, np.float64: 5e-14}
# T30a: the same after 1000 steps.
LATE_TOLERANCE = {np.float32: 1e-4, np.float64: 1e-12}

# Steps of two runs. On the GPU the many launches of the full test take a while.
SHORT_AND_FULL = [
    pytest.param((10, 10), id="short"),
    pytest.param((400, 600), id="full", marks=pytest.mark.many_launches),
]


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def device(request):
    request.getfixturevalue("gpu" if request.param == "cuda" else "cuda_module")
    return request.param


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("boundaries", BOUNDARIES)
def test_solver_matches_numpy(device, boundaries, dtype):
    """With the defaults: on the GPU the changes that were kept, on the CPU the plain version."""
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


def run_from_noise(solver, model, steps):
    fdtd_cases.start_from_noise(solver, model)
    for count in steps:
        solver.run(count)
    return solver


def assert_close(solver, reference, limit, message=""):
    """All fields and probes, relative to the largest value of all fields or of the probe."""
    scale = max(np.abs(reference.field(name)).max() for name in FIELDS)
    for name in FIELDS:
        difference = np.abs(solver.field(name) - reference.field(name)).max()
        assert difference <= limit * scale, (message, name)
    for name in reference.probes:
        expected = reference.probe(name)
        difference = np.abs(solver.probe(name) - expected).max()
        assert difference <= limit * np.abs(expected).max(), (message, name)


def assert_identical(solver, other, message=""):
    for name in FIELDS:
        np.testing.assert_array_equal(solver.field(name), other.field(name), message)
    for name in other.probes:
        np.testing.assert_array_equal(solver.probe(name), other.probe(name), message)


def as_tuple(launch):
    return tuple(launch.grid), tuple(launch.block)


def assert_launched_as_asked(solver, options, model, steps):
    """What the solver says about itself has to match its options.

    Otherwise one that ignores an option would pass the comparisons, and a benchmark would compare
    the plain version with itself.
    """
    grid, block = as_tuple(solver.launch())
    assert block == (options.get("block_z", 32), options.get("block_y", 4), 1), options
    assert grid[2] == model.shape[0], options
    launches_per_step = 1 if options.get("join_probes") else len(model.probes)
    assert solver.probe_launches() == launches_per_step * steps[-1], options
    assert (solver.materials() > 0) == options.get("material_table", False), options


def test_launch_of_one_step(cuda_module):
    """Blocks along z, y, x and points per block along z, y, x, for 22 x 18 x 20 points."""

    def launch(**options):
        cuda_options = cuda_module.CudaOptions()
        for name, value in options.items():
            setattr(cuda_options, name, value)
        return as_tuple(cuda_module.make_launch((22, 18, 20), cuda_options))

    assert launch() == ((1, 5, 22), (32, 4, 1))
    assert launch(block_z=1, block_y=128) == ((20, 1, 22), (1, 128, 1))
    assert launch(block_z=128, block_y=1) == ((1, 18, 22), (128, 1, 1))
    assert launch(block_z=10, block_y=6) == ((2, 3, 22), (10, 6, 1))  # fits exactly


@pytest.mark.cuda
@pytest.mark.parametrize("steps", SHORT_AND_FULL)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("boundaries", BOUNDARIES)
def test_launch_options_do_not_change_the_result(gpu, boundaries, dtype, steps):
    """T30b: every operation gets the same operands as in the plain version, so nothing may differ.

    T30a for the plain version comes first. Otherwise kernels that do nothing would pass.
    """
    model = fdtd_cases.busy_model_with_more_probes(BOUNDARIES[boundaries])
    problem = CompiledProblem(model, dtype)
    reference = run_from_noise(NumpyFdtd(model, dtype), model, steps)
    plain = CompiledFdtd(model, "cuda", dtype, problem=problem, **PLAIN)
    run_from_noise(plain, model, steps)
    assert_launched_as_asked(plain, PLAIN, model, steps)
    assert_close(plain, reference, LATE_TOLERANCE[dtype])

    for options in LAUNCH_OPTIONS:
        solver = CompiledFdtd(model, "cuda", dtype, problem=problem, **(PLAIN | options))
        run_from_noise(solver, model, steps)
        assert_launched_as_asked(solver, options, model, steps)
        assert_identical(solver, plain, str(options))


@pytest.mark.cuda
def test_joined_probes(gpu):
    """Their memory, and that a model without probes does not launch a kernel for nothing."""
    model = fdtd_cases.busy_model()
    plain, joined = (
        CompiledFdtd(model, "cuda", **(PLAIN | {"join_probes": join})) for join in (False, True)
    )
    for count in (3, 2):
        plain.run(count)
        joined.run(count)
        expected = plain.device_bytes()
        expected["probes"] *= 2  # 4 more bytes per point, for the number of its field
        assert joined.device_bytes() == expected
    model.probes.clear()
    without = CompiledFdtd(model, "cuda", **(PLAIN | {"join_probes": True}))
    without.run(5)
    assert without.probe_launches() == 0
    np.testing.assert_array_equal(without.field("Ez"), plain.field("Ez"))


@pytest.mark.cuda
@pytest.mark.parametrize("steps", SHORT_AND_FULL)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("boundaries", BOUNDARIES)
def test_material_table_on_the_gpu(gpu, boundaries, dtype, steps):
    """T30a for the kernel that uses the table. Launching it differently changes nothing (T30b)."""
    model = fdtd_cases.busy_model_with_more_probes(BOUNDARIES[boundaries])
    problem = CompiledProblem(model, dtype)
    reference = run_from_noise(NumpyFdtd(model, dtype), model, steps)
    alone, *others = (
        run_from_noise(
            CompiledFdtd(model, "cuda", dtype, problem=problem, **(PLAIN | options)), model, steps
        )
        for options in TABLE_OPTIONS
    )
    assert_launched_as_asked(alone, TABLE_OPTIONS[0], model, steps)
    assert_close(alone, reference, LATE_TOLERANCE[dtype])
    for solver, options in zip(others, TABLE_OPTIONS[1:], strict=True):
        assert solver.materials() == alone.materials()
        assert_launched_as_asked(solver, options, model, steps)
        assert_identical(solver, alone, str(options))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("boundaries", BOUNDARIES)
def test_material_table_gives_identical_results_on_the_cpu(cuda_module, boundaries, dtype):
    model = fdtd_cases.busy_model(BOUNDARIES[boundaries])
    problem = CompiledProblem(model, dtype)
    plain, table = (
        CompiledFdtd(model, "cpu", dtype, problem=problem, material_table=use)
        for use in (False, True)
    )
    pairs = set()  # counted in another way
    for ca, cb in model.e_coefficients().values():
        pairs |= set(zip(ca.astype(dtype).flat, cb.astype(dtype).flat, strict=True))
    assert (plain.materials(), table.materials()) == (0, len(pairs))
    for solver in (plain, table):
        run_from_noise(solver, model, (80, 120))
    assert_identical(table, plain)


def problem_with_pairs(model, count):
    """A problem in double whose coefficients have this many different pairs (ca, cb)."""
    problem = CompiledProblem(model, np.float64)
    points = np.prod(model.shape)
    for component in range(3):
        # The numbers of the materials are spread over all points and all three components.
        material = (np.arange(points) + component * count // 3) % count
        # ca takes 16 values and cb 17, so that neither of them alone tells the pairs apart.
        ca, cb = 1 - material % 16 / 100, (1 + material // 16) / 100
        problem.arrays.set_coefficients(component, ca, cb)
    return problem


def test_material_table_has_room_for_256_pairs(cuda_module):
    """One more does not fit into a byte. The message has to say what to do then."""
    model = fdtd_cases.busy_model()
    problem = problem_with_pairs(model, 256)
    plain, table = (
        CompiledFdtd(model, "cpu", np.float64, problem=problem, material_table=use)
        for use in (False, True)
    )
    assert table.materials() == 256
    for solver in (plain, table):
        run_from_noise(solver, model, (20,))
    assert_identical(table, plain)

    problem = problem_with_pairs(model, 257)
    with pytest.raises(ValueError, match="257 different pairs.*material_table=False"):
        CompiledFdtd(model, "cpu", np.float64, problem=problem, material_table=True)
    CompiledFdtd(model, "cpu", np.float64, problem=problem, material_table=False).run(1)


def test_defaults_are_the_changes_that_were_kept(cuda_module):
    """D-048: the GPU joins the probes and takes the table, the C++ solver keeps the arrays."""
    options = cuda_module.CudaOptions()
    assert (options.join_probes, options.material_table) == (True, True)
    assert (options.block_z, options.block_y) == (32, 4)  # V-015
    assert PLAIN == {"join_probes": False, "material_table": False}
    assert CompiledFdtd(fdtd_cases.busy_model(), "cpu").materials() == 0


def test_default_needs_a_table_that_fits(cuda_module):
    """With too many pairs the GPU solver says what to do, before it asks the GPU for anything."""
    model = fdtd_cases.busy_model()
    problem = problem_with_pairs(model, 257)
    with pytest.raises(ValueError, match="257 different pairs.*material_table=False"):
        CompiledFdtd(model, "cuda", np.float64, problem=problem)


@pytest.mark.cuda
def test_default_solver_on_the_gpu(gpu):
    model = fdtd_cases.busy_model()
    solver = CompiledFdtd(model, "cuda")
    run_from_noise(solver, model, (3,))
    assert_launched_as_asked(solver, TABLE_OPTIONS[-1], model, (3,))
    assert TABLE_OPTIONS[-1] == {"material_table": True, "join_probes": True}


def test_solver_without_its_material_table_is_refused(cuda_module):
    """Python makes the table first. C++ code that forgets it would read from a null pointer."""
    problem = CompiledProblem(fdtd_cases.busy_model(), np.float32)
    options = cuda_module.CudaOptions()
    options.material_table = True
    for make, option in ((cuda_module.make_cpu_fdtd, True), (cuda_module.make_cuda_fdtd, options)):
        with pytest.raises(ValueError, match="no material table"):
            make(problem.arrays, option)


def test_options_that_make_no_sense_are_refused(cuda_module):
    """Without an error, a benchmark would compare the plain version with itself and not notice."""
    model = fdtd_cases.busy_model()
    with pytest.raises(AttributeError, match="join_probe"):
        CompiledFdtd(model, "cuda", join_probe=True)
    with pytest.raises(TypeError, match="join_probes"):
        CompiledFdtd(model, "cpu", join_probes=True)
    for options in ({"block_z": 0}, {"block_y": -1}, {"block_z": 1, "block_y": 1025}):
        with pytest.raises(ValueError, match="block"):
            CompiledFdtd(model, "cuda", **options)
    with pytest.raises(ValueError, match="block"):
        CompiledFdtd(model, "cuda", block_z=64, block_y=32)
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


@pytest.mark.parametrize("options", [{"material_table": False}, {"material_table": True}])
@pytest.mark.parametrize("shape", [(2, 2, 2), (3, 34, 5), (33, 5, 66)])
def test_grid_sizes_around_the_block_size(device, shape, options):
    """The kernels work on blocks of 32 x 4 points, which rarely fit the grid exactly."""
    from pcbfield.fdtd_model import FdtdModel

    model = FdtdModel(*(np.arange(n) * 1e-3 for n in shape), boundaries="pmc")
    reference = NumpyFdtd(model)
    solver = CompiledFdtd(model, device, np.float64, **options)
    for s in (reference, solver):
        fdtd_cases.start_from_noise(s, model)
        s.run(20)
    for name in FIELDS:
        expected = reference.field(name)
        np.testing.assert_allclose(solver.field(name), expected, rtol=0, atol=1e-12)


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
    table = CompiledFdtd(model, "cpu", np.float64, problem=problem, material_table=True)
    changed = CompiledFdtd(model, "cpu", np.float64)
    for s in (expected, solver, table, changed):
        s.run(40)
    np.testing.assert_array_equal(solver.field("Ez"), expected.field("Ez"))
    np.testing.assert_array_equal(table.field("Ez"), expected.field("Ez"))
    assert not np.array_equal(changed.field("Ez"), expected.field("Ez"))


def test_later_changes_to_a_model_do_not_reach_its_solvers(cuda_module):
    """A source or probe added after a solver was made has no effect on it, in NumPy or C++."""
    unchanged = fdtd_cases.busy_model()
    for make_solver in (NumpyFdtd, lambda model: CompiledFdtd(model, "cpu", np.float64)):
        model = fdtd_cases.busy_model()
        solver, expected = make_solver(model), make_solver(unchanged)
        model.add_source("Ez", (9, 9, 9), np.ones(20))
        model.add_probe("late", "Ez", (9, 9, 9))
        solver.run(20)
        expected.run(20)
        np.testing.assert_array_equal(solver.field("Ez"), expected.field("Ez"))
        assert solver.records.keys() == expected.records.keys()


def test_problem_of_another_model_or_precision_is_refused(cuda_module):
    model, other = fdtd_cases.busy_model(), fdtd_cases.busy_model()
    problem = CompiledProblem(model, np.float64)
    with pytest.raises(ValueError, match="another"):
        CompiledFdtd(other, "cpu", np.float64, problem=problem)
    with pytest.raises(ValueError, match="another"):
        CompiledFdtd(model, "cpu", np.float32, problem=problem)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("material_table", [False, True])
def test_counted_bytes(device, dtype, material_table):
    model = fdtd_cases.busy_model(BOUNDARIES["mixed"])  # layers of 5 cells along x and y, not z
    solver = CompiledFdtd(model, device, dtype, material_table=material_table)
    real = np.dtype(dtype).itemsize
    nx, ny, nz = model.shape
    values = nx * ny * nz  # in an array of the grid
    # ca and cb per E component; with the table, one byte per E component and ca and cb per pair
    ca_and_cb = 6 * values * real
    if material_table:
        ca_and_cb = 3 * values + solver.materials() * 2 * real
    expected = {
        "fields": 6 * values * real,
        # besides them, three factors at every grid line and between the lines
        "coefficients": ca_and_cb + 3 * sum(2 * n - 1 for n in model.shape) * real,
        # per axis, two components of E and two of h have a derivative along it
        "psi": 4 * 2 * 5 * (ny * nz + nx * nz) * real,
        "sources": (5 + 1) * (4 + real),  # an index of 4 bytes and a weight per point
        # an index of 4 bytes per point; the GPU joins them by default, with the number of the field
        "probes": 7 * 5 * 4 * (2 if device == "cuda" else 1),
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


def test_without_the_compiled_module_the_error_says_how_to_build_it(monkeypatch):
    import pcbfield

    monkeypatch.delattr(pcbfield, "_cuda", raising=False)
    monkeypatch.setitem(sys.modules, "pcbfield._cuda", None)  # importing it now fails
    with pytest.raises(ImportError, match="PCBFIELD_CUDA=ON uv sync"):
        CompiledProblem(fdtd_cases.busy_model())
