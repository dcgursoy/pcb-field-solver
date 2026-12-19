"""The C++ and CUDA solvers against the NumPy reference, on problems that use every feature.

The CPU solver uses the same update functions as the CUDA kernels (cuda/fdtd_update.h). So most
mistakes in the arithmetic show up here even without a GPU.
"""

import numpy as np
import pytest

from pcbfield import fdtd_cases
from pcbfield.fdtd_cases import (
    BOUNDARIES,
    COMBINED_MIXED_OPTIONS,
    COMBINED_OPTIONS,
    LAUNCH_OPTIONS,
    MIXED_OPTIONS,
    ONE_KERNEL_OPTIONS,
    SHARED_OPTIONS,
    TABLE_OPTIONS,
)
from pcbfield.fdtd_compiled import CompiledFdtd, CompiledProblem
from pcbfield.fdtd_numpy import FIELDS, NumpyFdtd

# Allowed difference relative to the largest value, after 200 steps. The GPU rounds a multiplication
# and an addition once where the CPU rounds twice, so the results cannot be identical.
TOLERANCE = {np.float32: 2e-5, np.float64: 5e-14}
# T30a: the same after 1000 steps.
LATE_TOLERANCE = {np.float32: 1e-4, np.float64: 1e-12}
# T30c: the same for fields in double with ca and cb in single.
MIXED_TOLERANCE = 1e-4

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


def as_tuples(launches):
    return [(launch.first, tuple(launch.grid), tuple(launch.block)) for launch in launches]


def assert_launched_as_asked(solver, options, model, steps):
    """What the solver says about itself has to match its options.

    Otherwise one that ignores an option would pass the comparisons, and a benchmark would compare
    the plain version with itself.
    """
    launches = as_tuples(solver.launches())
    block = (options.get("block_z", 32), options.get("block_y", 4), 1)
    assert {launch[2] for launch in launches} == {block}, options
    assert launches[0][1][2] == options.get("slab", model.shape[0]), options
    launches_per_step = 1 if options.get("join_probes") else len(model.probes)
    assert solver.probe_launches() == launches_per_step * steps[-1], options
    assert (solver.materials() > 0) == options.get("material_table", False), options
    assert solver.mixed_precision() == options.get("mixed_precision", False), options
    assert solver.shared_memory() == options.get("shared_memory", False), options
    assert solver.pad_rows() == options.get("pad_rows", False), options
    assert solver.one_kernel() == options.get("one_kernel", False), options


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
    plain = run_from_noise(CompiledFdtd(model, "cuda", dtype, problem=problem), model, steps)
    assert_close(plain, reference, LATE_TOLERANCE[dtype])

    for options in LAUNCH_OPTIONS:
        solver = CompiledFdtd(model, "cuda", dtype, problem=problem, **options)
        run_from_noise(solver, model, steps)
        assert_launched_as_asked(solver, options, model, steps)
        assert_identical(solver, plain, str(options))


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
        run_from_noise(CompiledFdtd(model, "cuda", dtype, problem=problem, **options), model, steps)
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


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_padded_rows_give_identical_results_on_the_cpu(cuda_module, dtype):
    """T30b for the arrays: the C++ solver keeps the same padded arrays as the GPU.

    So CI can check that every array of the grid, and the points of sources and probes, are found in
    the longer rows. busy_model has 20 points along z, which become 32. Its mixed boundaries have
    layers, electric and magnetic walls. The pulse of the sources ends in the second run.
    """
    model = fdtd_cases.busy_model_with_more_probes(BOUNDARIES["mixed"])
    problem = CompiledProblem(model, dtype)
    variants = [{}, {"material_table": True}]
    if dtype == np.float64:
        variants.append({"mixed_precision": True})
    for options in variants:
        plain, padded = (
            CompiledFdtd(model, "cpu", dtype, problem=problem, pad_rows=pad, **options)
            for pad in (False, True)
        )
        assert padded.pad_rows() and not plain.pad_rows()
        for solver in (plain, padded):
            run_from_noise(solver, model, (40, 60))
        assert padded.field("Ez").shape == model.shape
        assert_identical(padded, plain, str(options))


def test_material_table_has_room_for_256_pairs(cuda_module):
    """One more does not fit into a byte. The message has to say what to do then."""
    model = fdtd_cases.busy_model()
    points = np.prod(model.shape)

    def problem_with(count):
        problem = CompiledProblem(model, np.float64)
        for component in range(3):
            # The numbers of the materials are spread over all points and all three components.
            material = (np.arange(points) + component * count // 3) % count
            # ca takes 16 values and cb 17, so that neither of them alone tells the pairs apart.
            ca, cb = 1 - material % 16 / 100, (1 + material // 16) / 100
            problem.arrays.set_coefficients(component, ca, cb)
        return problem

    problem = problem_with(256)
    plain, table = (
        CompiledFdtd(model, "cpu", np.float64, problem=problem, material_table=use)
        for use in (False, True)
    )
    assert table.materials() == 256
    for solver in (plain, table):
        run_from_noise(solver, model, (20,))
    assert_identical(table, plain)

    problem = problem_with(257)
    with pytest.raises(ValueError, match="257 different pairs.*material_table=False"):
        CompiledFdtd(model, "cpu", np.float64, problem=problem, material_table=True)
    CompiledFdtd(model, "cpu", np.float64, problem=problem, material_table=False).run(1)


def numpy_with_coefficients_in_single(model):
    """The reference does what mixed precision is meant to do if it gets ca and cb in single."""
    reference = NumpyFdtd(model, np.float64)
    reference.e_coefficients = {
        name: (ca.astype(np.float32), cb.astype(np.float32))
        for name, (ca, cb) in reference.e_coefficients.items()
    }
    return reference


@pytest.mark.parametrize("boundaries", BOUNDARIES)
def test_mixed_precision_on_the_cpu(cuda_module, boundaries):
    """T30c with the C++ solver, which runs the update function of the kernel.

    The limit of T30c is so wide that a solver all in single would pass. So the numbers also have to
    be those of NumPy with ca and cb in single, every one of them. The plain C++ solver in double
    takes the place of NumPy in double, whose numbers it gives (test_phase5_identical.py), to save
    time.
    """
    model = fdtd_cases.busy_model(BOUNDARIES[boundaries])
    problem = CompiledProblem(model, np.float64)
    rounded = numpy_with_coefficients_in_single(model)
    in_double, mixed = (
        CompiledFdtd(model, "cpu", np.float64, problem=problem, mixed_precision=use)
        for use in (False, True)
    )
    for solver in (rounded, in_double, mixed):
        run_from_noise(solver, model, (400, 600))
    assert mixed.mixed_precision() and not in_double.mixed_precision()
    assert mixed.field("Ez").dtype == np.float64
    assert_close(mixed, in_double, MIXED_TOLERANCE)
    assert_identical(mixed, rounded)
    assert not np.array_equal(mixed.field("Ez"), in_double.field("Ez"))


@pytest.mark.cuda
@pytest.mark.parametrize("steps", SHORT_AND_FULL)
@pytest.mark.parametrize("boundaries", BOUNDARIES)
def test_mixed_precision_on_the_gpu(gpu, boundaries, steps):
    """T30c. Apart from ca and cb it has to be as close to NumPy as a solver in double (T30a)."""
    model = fdtd_cases.busy_model_with_more_probes(BOUNDARIES[boundaries])
    problem = CompiledProblem(model, np.float64)
    in_double, rounded = (
        run_from_noise(solver, model, steps)
        for solver in (NumpyFdtd(model, np.float64), numpy_with_coefficients_in_single(model))
    )
    alone, *others = (
        run_from_noise(
            CompiledFdtd(model, "cuda", np.float64, problem=problem, **options), model, steps
        )
        for options in MIXED_OPTIONS
    )
    assert_launched_as_asked(alone, MIXED_OPTIONS[0], model, steps)
    assert_close(alone, in_double, MIXED_TOLERANCE)
    assert_close(alone, rounded, LATE_TOLERANCE[np.float64])
    for solver, options in zip(others, MIXED_OPTIONS[1:], strict=True):
        assert_launched_as_asked(solver, options, model, steps)
        assert_identical(solver, alone, str(options))


@pytest.mark.parametrize("solver", ["cpu", "cuda"])
def test_mixed_precision_that_makes_no_sense_is_refused(cuda_module, solver):
    """In single nothing would change, and the material table has no arrays ca and cb.

    A solver that ignored one of the options would be measured under the wrong name.
    """
    model = fdtd_cases.busy_model()
    with pytest.raises(ValueError, match="needs fields in double"):
        CompiledFdtd(model, solver, np.float32, mixed_precision=True)
    with pytest.raises(ValueError, match="mixed_precision and material_table exclude each other"):
        CompiledFdtd(model, solver, np.float64, mixed_precision=True, material_table=True)


@pytest.mark.cuda
@pytest.mark.parametrize("steps", SHORT_AND_FULL)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("boundaries", BOUNDARIES)
def test_shared_memory_on_the_gpu(gpu, boundaries, dtype, steps):
    """T30a for the kernel that uses shared memory. Launching it differently changes nothing (T30b).

    The C++ solver cannot run this kernel, so no other test looks at its arithmetic.
    """
    model = fdtd_cases.busy_model_with_more_probes(BOUNDARIES[boundaries])
    problem = CompiledProblem(model, dtype)
    reference = run_from_noise(NumpyFdtd(model, dtype), model, steps)
    alone, *others = (
        run_from_noise(CompiledFdtd(model, "cuda", dtype, problem=problem, **options), model, steps)
        for options in SHARED_OPTIONS
    )
    assert_launched_as_asked(alone, SHARED_OPTIONS[0], model, steps)
    assert_close(alone, reference, LATE_TOLERANCE[dtype])
    for solver, options in zip(others, SHARED_OPTIONS[1:], strict=True):
        assert_launched_as_asked(solver, options, model, steps)
        assert_identical(solver, alone, str(options))


@pytest.mark.cuda
@pytest.mark.parametrize("slab", [0, 5])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    ("ny", "nz"),
    [
        (16, 64),  # two blocks of 8 x 32 each way, which fit exactly
        (17, 65),  # a third block with a single row of points
        (15, 63),  # the last row is missing
        (12, 35),  # the first block ends inside the upper absorbing layers
    ],
)
def test_edges_of_the_blocks_with_shared_memory(gpu, ny, nz, dtype, slab):
    """There a thread needs E from the next block, or there is no next point.

    The grid of busy_model has only one block along z. Nothing else but the layers is needed here: a
    wrong value at an edge is as large as the noise itself.
    """
    from pcbfield.fdtd_model import FdtdModel

    model = FdtdModel(*(np.arange(n) * 1e-3 for n in (12, ny, nz)), boundaries="cpml", pml_cells=5)
    reference = run_from_noise(NumpyFdtd(model, dtype), model, (20,))
    options = {**fdtd_cases.SHARED_BLOCK, "shared_memory": True, "slab": slab}
    solver = run_from_noise(CompiledFdtd(model, "cuda", dtype, **options), model, (20,))
    assert solver.launches()[0].grid[:2] == [-(-nz // 32), -(-ny // 8)]
    assert_close(solver, reference, TOLERANCE[dtype])


def test_shared_memory_needs_its_block(cuda_module):
    """With other blocks the copy of E would lack rows, or be larger than the shared memory."""
    model = fdtd_cases.busy_model()
    for block in ({}, {"block_z": 32, "block_y": 4}, {"block_z": 8, "block_y": 32}):
        with pytest.raises(ValueError, match="shared_memory needs block_z=32 and block_y=8"):
            CompiledFdtd(model, "cuda", shared_memory=True, **block)
    with pytest.raises(TypeError, match="shared_memory"):  # it has no such memory
        CompiledFdtd(model, "cpu", shared_memory=True)
    assert not CompiledFdtd(model, "cpu").shared_memory()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("boundaries", ["cpml", "mixed"])
def test_one_kernel_gives_identical_results_on_the_cpu(cuda_module, boundaries, dtype):
    """The C++ solver runs the update of the kernel for h and E (fdtd_update.h).

    It fuses no operations, so its numbers have to be those of the plain update, all of them. With
    "cpml" the layers lie on all faces, so every array of psi has its second copy. The first run has
    an odd number of steps, so the second starts from the other copy.
    """
    model = fdtd_cases.busy_model_with_more_probes(BOUNDARIES[boundaries])
    problem = CompiledProblem(model, dtype)
    for options in ({}, {"material_table": True}):
        plain, one = (
            CompiledFdtd(model, "cpu", dtype, problem=problem, one_kernel=use, **options)
            for use in (False, True)
        )
        assert one.one_kernel() and not plain.one_kernel()
        for solver in (plain, one):
            run_from_noise(solver, model, (41, 59))
        assert_identical(one, plain, str(options))


@pytest.mark.cuda
@pytest.mark.parametrize("steps", SHORT_AND_FULL)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("boundaries", BOUNDARIES)
def test_one_kernel_on_the_gpu(gpu, boundaries, dtype, steps):
    """T30a, alone and with the table. Moving launches or data changes nothing (T30b)."""
    model = fdtd_cases.busy_model_with_more_probes(BOUNDARIES[boundaries])
    problem = CompiledProblem(model, dtype)
    reference = run_from_noise(NumpyFdtd(model, dtype), model, steps)
    alone, moved, with_table = (
        run_from_noise(CompiledFdtd(model, "cuda", dtype, problem=problem, **options), model, steps)
        for options in ONE_KERNEL_OPTIONS
    )
    for solver, options in zip((alone, moved, with_table), ONE_KERNEL_OPTIONS, strict=True):
        assert_launched_as_asked(solver, options, model, steps)
    for solver in (alone, with_table):
        assert_close(solver, reference, LATE_TOLERANCE[dtype])
    assert_identical(moved, alone)


@pytest.mark.parametrize("solver", ["cpu", "cuda"])
def test_one_kernel_with_mixed_precision_is_refused(cuda_module, solver):
    """There is no such kernel. A solver that ignored an option would run under a wrong name."""
    model = fdtd_cases.busy_model()
    with pytest.raises(ValueError, match="one_kernel and mixed_precision exclude each other"):
        CompiledFdtd(model, solver, np.float64, one_kernel=True, mixed_precision=True)


def test_one_kernel_refuses_what_it_replaces(cuda_module):
    """The kernel for h in shared memory is a kernel for h, and slabs are made for two kernels."""
    model = fdtd_cases.busy_model()
    with pytest.raises(ValueError, match="one_kernel and shared_memory exclude each other"):
        CompiledFdtd(model, "cuda", one_kernel=True, shared_memory=True, **fdtd_cases.SHARED_BLOCK)
    for slab in (1, 4, 1000):
        with pytest.raises(ValueError, match="one_kernel takes no slabs"):
            CompiledFdtd(model, "cuda", one_kernel=True, slab=slab)


@pytest.mark.cuda
@pytest.mark.parametrize("steps", SHORT_AND_FULL)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("boundaries", BOUNDARIES)
def test_largest_combinations_on_the_gpu(gpu, boundaries, dtype, steps):
    """T30a, and in double T30c, for the largest sets of changes that session 2 may combine.

    No test of a single change has more than three of them at once.
    """
    model = fdtd_cases.busy_model_with_more_probes(BOUNDARIES[boundaries])
    problem = CompiledProblem(model, dtype)
    reference = run_from_noise(NumpyFdtd(model, dtype), model, steps)
    for options in COMBINED_OPTIONS:
        solver = CompiledFdtd(model, "cuda", dtype, problem=problem, **options)
        run_from_noise(solver, model, steps)
        assert_launched_as_asked(solver, options, model, steps)
        assert_close(solver, reference, LATE_TOLERANCE[dtype], str(options))
    if dtype == np.float64:
        mixed = CompiledFdtd(model, "cuda", dtype, problem=problem, **COMBINED_MIXED_OPTIONS)
        run_from_noise(mixed, model, steps)
        rounded = run_from_noise(numpy_with_coefficients_in_single(model), model, steps)
        assert_launched_as_asked(mixed, COMBINED_MIXED_OPTIONS, model, steps)
        assert_close(mixed, reference, MIXED_TOLERANCE)
        assert_close(mixed, rounded, LATE_TOLERANCE[dtype])


def test_solver_without_its_material_table_is_refused(cuda_module):
    """Python makes the table first. C++ code that forgets it would read from a null pointer."""
    problem = CompiledProblem(fdtd_cases.busy_model(), np.float32)
    options = cuda_module.CudaOptions()
    options.material_table = True
    for make, arguments in (
        (cuda_module.make_cpu_fdtd, (True, False)),
        (cuda_module.make_cuda_fdtd, (options,)),
    ):
        with pytest.raises(ValueError, match="no material table"):
            make(problem.arrays, *arguments)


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


@pytest.mark.parametrize("options", [{}, {"pad_rows": True}, {"one_kernel": True}])
@pytest.mark.parametrize("shape", [(2, 2, 2), (3, 34, 5), (33, 5, 66)])
def test_grid_sizes_around_the_block_size(device, shape, options):
    """The kernels work on blocks of 32 x 4 points, which rarely fit the grid exactly.

    Padded, the rows of 2, 5 and 66 points take 32, 32 and 96.
    """
    from pcbfield.fdtd_model import FdtdModel

    model = FdtdModel(*(np.arange(n) * 1e-3 for n in shape), boundaries="pmc")
    reference = NumpyFdtd(model)
    solver = CompiledFdtd(model, device, np.float64, **options)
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
    table = CompiledFdtd(model, "cpu", np.float64, problem=problem, material_table=True)
    changed = CompiledFdtd(model, "cpu", np.float64)
    for s in (expected, solver, table, changed):
        s.run(40)
    np.testing.assert_array_equal(solver.field("Ez"), expected.field("Ez"))
    np.testing.assert_array_equal(table.field("Ez"), expected.field("Ez"))
    assert not np.array_equal(changed.field("Ez"), expected.field("Ez"))


def test_problem_of_another_model_or_precision_is_refused(cuda_module):
    model, other = fdtd_cases.busy_model(), fdtd_cases.busy_model()
    problem = CompiledProblem(model, np.float64)
    with pytest.raises(ValueError, match="another"):
        CompiledFdtd(other, "cpu", np.float64, problem=problem)
    with pytest.raises(ValueError, match="another"):
        CompiledFdtd(model, "cpu", np.float32, problem=problem)


@pytest.mark.parametrize(
    ("dtype", "options"),
    [
        (np.float32, ()),
        (np.float64, ()),
        (np.float32, ("material_table",)),
        (np.float64, ("material_table",)),
        (np.float64, ("mixed_precision",)),
        (np.float32, ("pad_rows",)),
        (np.float64, ("pad_rows", "material_table")),
        (np.float64, ("pad_rows", "mixed_precision")),
        (np.float32, ("one_kernel",)),
        (np.float64, ("one_kernel", "material_table", "pad_rows")),
    ],
)
def test_counted_bytes(device, dtype, options):
    model = fdtd_cases.busy_model(BOUNDARIES["mixed"])  # layers of 5 cells along x and y, not z
    solver = CompiledFdtd(model, device, dtype, **dict.fromkeys(options, True))
    real = np.dtype(dtype).itemsize
    nx, ny, nz = model.shape
    # Values in an array of the grid. Padded, the rows of 20 points take 32.
    values = nx * ny * (32 if "pad_rows" in options else nz)
    # ca and cb per E component; with the table, one byte per E component and ca and cb per pair
    ca_and_cb = 6 * values * real
    if "material_table" in options:
        ca_and_cb = 3 * values + solver.materials() * 2 * real
    if "mixed_precision" in options:
        ca_and_cb = 6 * values * 4
    copies = 2 if "one_kernel" in options else 1  # of E and h, and of the psi of E
    expected = {
        "fields": copies * 6 * values * real,
        # besides them, three factors at every grid line and between the lines
        "coefficients": ca_and_cb + 3 * sum(2 * n - 1 for n in model.shape) * real,
        # per axis, two components of E and two of h have a derivative along it. Never padded.
        "psi": (2 * copies + 2) * 2 * 5 * (ny * nz + nx * nz) * real,
        "sources": (5 + 1) * (4 + real),  # an index of 4 bytes and a weight per point
        "probes": 7 * 5 * 4,
        "records": 0,
    }
    assert solver.device_bytes() == expected
    solver.run(3)
    solver.run(2)
    assert solver.device_bytes() == expected | {"records": 2 * 7 * 5 * real}  # the last run only


@pytest.mark.parametrize("nz", [32, 64])
def test_rows_on_a_multiple_of_32_are_not_padded(device, nz):
    """Rows that already start on a multiple of 32 points get no extra points (box-cpml-256)."""
    from pcbfield.fdtd_model import FdtdModel

    model = FdtdModel(*(np.arange(n) * 1e-3 for n in (3, 4, nz)), boundaries="pmc")
    plain, padded = (CompiledFdtd(model, device, np.float32, pad_rows=pad) for pad in (False, True))
    assert padded.pad_rows()
    assert padded.device_bytes() == plain.device_bytes()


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
