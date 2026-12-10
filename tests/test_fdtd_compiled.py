"""The C++ and CUDA solvers against the NumPy reference, on problems that use every feature.

The CPU solver uses the same update functions as the CUDA kernels (cuda/fdtd_update.h). So most
mistakes in the arithmetic show up here even without a GPU.
"""

import numpy as np
import pytest

from pcbfield import fdtd_cases
from pcbfield.fdtd_compiled import CompiledFdtd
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
