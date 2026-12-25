"""Phase 2 validation of the NumPy FDTD solver. See also analysis/phase2_validation.py."""

import numpy as np
import pytest
from scipy.constants import epsilon_0

from pcbfield import fdtd_cases, fdtd_model, fdtd_theory
from pcbfield.fdtd_model import C0, FdtdModel
from pcbfield.fdtd_numpy import NumpyFdtd
from pcbfield.signals import gaussian_pulse, strongest_frequency

MM = 1e-3


# ---- 1. speed of a plane wave -------------------------------------------------------------------


@pytest.mark.parametrize("eps_r", [1.0, 4.2])
def test_plane_wave_travels_at_the_speed_of_light(eps_r):
    """With at least 40 cells per wavelength, within 0.1 %."""
    frequencies = np.linspace(2e9, C0 / np.sqrt(eps_r) / (40 * MM), 5)
    speed, dt = fdtd_cases.plane_wave_speed(NumpyFdtd, frequencies, eps_r=eps_r)
    np.testing.assert_allclose(speed, C0 / np.sqrt(eps_r), rtol=1e-3)


# ---- 2. absorbing boundary ----------------------------------------------------------------------


def test_cpml_reflects_less_than_minus_40_db():
    """Compared with a cube so large that nothing comes back from its walls in this time."""
    steps = 140
    settings = {"steps": steps, "bandwidth": 35e9}
    large = fdtd_cases.radiated_signal(NumpyFdtd, 46, "pec", 0, **settings)
    small = fdtd_cases.radiated_signal(NumpyFdtd, 20, "cpml", 10, **settings)
    assert np.all(fdtd_cases.reflection_db(small, large) < -70)  # required: -40
    # The same cube with conducting walls fails clearly, so the comparison does see reflections.
    walls = fdtd_cases.radiated_signal(NumpyFdtd, 20, "pec", 0, **settings)
    assert np.all(fdtd_cases.reflection_db(walls, large) > -20)


def test_nothing_lingers_after_a_slow_pulse():
    """The source and the probes are much closer to the layer than a wavelength.

    Once the pulse has passed, the field would be zero without the layer. All that is left comes
    from the layer, where currents flow on for a long time.
    """
    ez, whole_e = fdtd_cases.left_after_pulse_db(NumpyFdtd, 10, bandwidth=35e9 / 4, steps=2000)
    assert ez < -40
    assert whole_e < -40


def _line_into_a_layer():
    line = np.arange(31) * MM
    return FdtdModel(line, line, line, boundaries="cpml")


def test_cpml_absorbs_slow_waves():
    """From 300 MHz on, where a wavelength is 100 times the thickness of the layer."""
    frequencies = np.array([0.3e9, 1e9, 5e9, 20e9])
    reflection = fdtd_cases.plane_wave_reflection(NumpyFdtd, frequencies, steps=4000)
    assert np.all(20 * np.log10(reflection) < -80)  # required: -40


def test_cpml_absorbs_plane_waves_from_50_mhz_on(monkeypatch):
    """With cells of 1 mm. A time-domain run would have to be very long to show this."""
    model = _line_into_a_layer()
    frequencies = np.geomspace(0.05e9, 30e9, 30)
    reflection = [fdtd_theory.cpml_reflection(model, f) for f in frequencies]
    assert max(reflection) < 0.01  # -40 dB
    monkeypatch.setattr(fdtd_model, "CPML_ALPHA", 0.1)
    assert fdtd_theory.cpml_reflection(model, 0.05e9) > 0.01


def test_cpml_alpha_of_one_model(monkeypatch):
    """cpml_alpha replaces CPML_ALPHA for one model; without it the model follows CPML_ALPHA."""
    line = np.arange(31) * MM

    def coefficients(model):
        return [(part.b, part.c) for pair in model.absorption() for part in pair]

    own = coefficients(FdtdModel(line, line, line, cpml_alpha=0.1))
    default = FdtdModel(line, line, line)
    assert not np.allclose(own[0][0], coefficients(default)[0][0])
    monkeypatch.setattr(fdtd_model, "CPML_ALPHA", 0.1)
    for (b, c), (b_default, c_default) in zip(own, coefficients(default), strict=True):
        np.testing.assert_array_equal(b, b_default)
        np.testing.assert_array_equal(c, c_default)


def test_reflection_of_the_layer_agrees_with_theory(monkeypatch):
    """With a layer so bad that its reflection can be measured precisely."""
    monkeypatch.setattr(fdtd_model, "CPML_ALPHA", 1.0)
    frequencies = np.array([1e9, 2e9])
    measured = fdtd_cases.plane_wave_reflection(NumpyFdtd, frequencies, steps=4000)
    theory = [fdtd_theory.cpml_reflection(_line_into_a_layer(), f) for f in frequencies]
    # The end of this short record causes errors of up to 7 %.
    np.testing.assert_allclose(measured, theory, rtol=0.1)


def test_cpml_stays_stable_with_a_dielectric_and_a_conductor_running_into_it():
    line = np.arange(31) * MM
    model = FdtdModel(line, line, line, boundaries=(("cpml",) * 2, ("cpml",) * 2, ("pec", "cpml")))
    everywhere = (-np.inf, np.inf)
    model.add_dielectric(everywhere, everywhere, (0, 4 * MM), 4.2)
    model.add_conductor(everywhere, (13 * MM, 17 * MM), (4 * MM, 4 * MM))
    pulse = gaussian_pulse(model.dt, 300, 30e9)
    model.add_source("Ez", (15, slice(13, 18), slice(0, 4)), pulse)
    solver = NumpyFdtd(model)

    def largest_field():
        """During 20 steps. At a single moment, an oscillating field can happen to be small."""
        largest = 0.0
        for _ in range(20):
            solver.run(1)
            largest = max(largest, *(np.abs(solver.field(n)).max() for n in ("Ex", "Ey", "Ez")))
        return largest

    solver.run(300)
    early = largest_field()
    solver.run(2660)
    assert largest_field() < 0.5 * early


# ---- 3. resonances of a cavity ------------------------------------------------------------------


@pytest.mark.parametrize(
    "cells, steps, limit",
    [((10, 8, 6), 5000, 2e-2), ((10, 8, 6), 9000, 2e-2), ((20, 16, 12), 8000, 5e-3)],
)
def test_cavity_resonances(cells, steps, limit):
    """The eight lowest modes, against their analytical frequencies and against those on a grid."""
    size = np.array([30, 24, 18]) * MM
    modes = [(1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1), (2, 1, 0), (2, 0, 1), (1, 2, 0), (2, 1, 1)]
    measured, expected, on_grid = fdtd_cases.cavity_resonances(NumpyFdtd, size, cells, modes, steps)
    np.testing.assert_allclose(measured, expected, rtol=limit)
    np.testing.assert_allclose(measured, on_grid, rtol=1e-5)


def test_cavity_on_an_uneven_grid():
    """Within 0.1 % of the analytical frequency, with cells of 0.5 to 1.5 mm."""
    widths = [1, 1.5] * 8 + [1, 0.5] * 8, [0.5] * 10 + [1] * 11, [1]
    lines = [np.append(0, np.cumsum(width)) * MM for width in widths]
    model = FdtdModel(*lines, boundaries="pec")
    expected = fdtd_theory.cavity_frequency((1, 1, 0), [line[-1] for line in lines])
    steps = 6000
    model.add_source("Ez", (9, 7, 0), gaussian_pulse(model.dt, steps, 2 * expected))
    model.add_probe("probe", "Ez", (11, 9, 0))
    solver = NumpyFdtd(model)
    solver.run(steps)
    signal = solver.probe("probe")[steps // 8 :]
    measured = strongest_frequency(signal, model.dt, 0.9 * expected, 1.1 * expected)
    assert measured == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("parallel", [True, False])
def test_cavity_with_a_dielectric(parallel):
    """E parallel to the surface of the dielectric, and E crossing it."""
    expected = fdtd_theory.filled_cavity_frequency(20 * MM, 12 * MM, 4 * MM, 4.2, parallel)
    coarse, fine = (
        fdtd_cases.filled_cavity_resonance(NumpyFdtd, refinement, expected, parallel) / expected - 1
        for refinement in (1, 2)
    )
    assert abs(coarse) < 5e-3
    assert coarse / fine == pytest.approx(4, rel=0.2)  # the error is of second order


# ---- 4. numerical dispersion --------------------------------------------------------------------


@pytest.mark.parametrize(
    "cells, cell_size, mode, courant",
    [
        ((10, 8, 1), (1, 1, 1), (1, 1, 0), 0.99),
        ((10, 10, 1), (1, 1, 1), (4, 1, 0), 0.99),  # under 5 cells per wavelength
        ((9, 8, 7), (1, 1, 1), (1, 1, 1), 0.5),
        ((9, 8, 7), (1.0, 0.6, 1.7), (3, 2, 4), 0.99),
    ],
)
def test_dispersion_relation(cells, cell_size, mode, courant):
    """Up to rounding errors, for waves in different directions and on cells that are not cubes."""
    size = np.array(cell_size) * MM
    measured, theory = fdtd_cases.cavity_mode_frequency(NumpyFdtd, cells, size, mode, courant)
    assert measured == pytest.approx(theory, rel=1e-11)


def test_plane_wave_follows_the_dispersion_relation():
    """A traveling wave with 8 to 20 cells per wavelength."""
    frequencies = C0 / (MM * np.array([20.0, 12.0, 8.0]))
    speed, dt = fdtd_cases.plane_wave_speed(NumpyFdtd, frequencies)
    on_grid = [
        fdtd_theory.yee_frequency([2 * np.pi * f / v, 0, 0], (MM,) * 3, dt)
        for f, v in zip(frequencies, speed, strict=True)
    ]
    np.testing.assert_allclose(on_grid, frequencies, rtol=1e-4)
    assert np.all(speed < C0)


# ---- properties of the equations and of the model -----------------------------------------------


def test_time_step_limit():
    """Stable 0.1 % below the largest possible time step, unstable 0.1 % above it.

    The Courant limit is for the shortest waves a grid can hold, with two cells per wavelength. The
    shortest in a box of 8 cells has 7 half waves along each axis, which allows a little more.
    """
    line = np.arange(9) * MM
    limit = 1 / np.sin(7 / 8 * np.pi / 2)
    largest = []
    for courant in (0.999 * limit, 1.001 * limit):
        model = FdtdModel(line, line, line, boundaries="pec", courant=courant)
        solver = NumpyFdtd(model)
        fdtd_cases.start_from_noise(solver, model)
        solver.run(1000)
        largest.append(np.abs(solver.field("Ez")).max())
    assert largest[0] < 100
    assert largest[1] > 1e10


def test_field_in_a_conducting_dielectric_decays():
    """A mode of a cavity with a lossy filling decays like exp(-conductivity t / (2 eps))."""
    x, y, z = np.arange(21) * MM, np.arange(17) * MM, np.arange(2) * MM
    model = FdtdModel(x, y, z, boundaries="pec")
    eps_r, conductivity = 4.2, 0.15
    model.add_dielectric((0, 1), (0, 1), (0, 1), eps_r, conductivity)
    solver = NumpyFdtd(model)
    pattern = np.outer(np.sin(np.pi * x / x[-1]), np.sin(np.pi * y / y[-1]))
    solver.set_field("Ez", pattern[:, :, None] * np.array([1.0, 0.0]))

    amplitude = []
    for _ in range(2):  # the largest value during each of two long periods
        peak = 0.0
        for _ in range(400):
            solver.run(1)
            peak = max(peak, np.abs(solver.field("Ez")).max())
        amplitude.append(peak)
    expected = np.exp(-conductivity * 400 * model.dt / (2 * eps_r * epsilon_0))
    assert 0.05 < expected < 0.5
    assert amplitude[1] / amplitude[0] == pytest.approx(expected, rel=0.02)


def test_conductor_encloses_a_cavity_like_the_boundary_does():
    """A box cut out of a larger grid by conducting sheets gives the same numbers as a grid of its
    own with conducting boundaries."""
    line = np.arange(9) * MM
    alone = FdtdModel(line, line, line, boundaries="pec")
    large = np.arange(15) * MM
    enclosed = FdtdModel(large, large, large, boundaries="pec")
    low, high = 3 * MM, 11 * MM
    for axis in range(3):
        for position in (low, high):
            box = [(low, high)] * 3
            box[axis] = (position, position)
            enclosed.add_conductor(*box)
    results = []
    for model, offset in ((alone, 0), (enclosed, 3)):
        model.add_source("Ey", tuple(n + offset for n in (2, 3, 5)), np.ones(5))
        solver = NumpyFdtd(model)
        solver.run(100)
        inside = (slice(offset, offset + 9),) * 3
        results.append(solver.field("Ez")[inside])
        if offset:
            outside = solver.field("Ez")
            outside[inside] = 0
            assert not outside.any()
    np.testing.assert_allclose(results[1], results[0], atol=1e-13)


def test_magnetic_wall_is_a_symmetry_plane():
    """Half a problem with a magnetic wall equals one half of the whole symmetric problem."""
    whole_x, half_x, other = np.arange(17) * MM, np.arange(9) * MM, np.arange(8) * MM
    whole = FdtdModel(whole_x, other, other, boundaries="pec")
    half = FdtdModel(half_x, other, other, boundaries=(("pmc", "pec"), ("pec",) * 2, ("pec",) * 2))
    whole.add_source("Ez", (8, 3, 4), np.ones(5))
    half.add_source("Ez", (0, 3, 4), np.ones(5))
    solvers = [NumpyFdtd(whole), NumpyFdtd(half)]
    for solver in solvers:
        solver.run(100)
    for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
        np.testing.assert_allclose(
            solvers[0].field(name)[8:], solvers[1].field(name), atol=1e-13, err_msg=name
        )


def test_magnetic_wall_opposite_an_absorbing_layer():
    """The same with layers on all other sides. There must be no layer in front of the wall."""
    whole_x, half_x, other = np.arange(41) * MM, np.arange(21) * MM, np.arange(25) * MM
    layers = ("cpml", "cpml")
    signals = []
    for x, first, plane in ((whole_x, "cpml", 20), (half_x, "pmc", 0)):
        boundaries = ((first, "cpml"), layers, layers)
        model = FdtdModel(x, other, other, boundaries=boundaries, pml_cells=8)
        model.add_source("Ez", (plane, 12, 12), gaussian_pulse(model.dt, 200, 30e9))
        model.add_probe("probe", "Ez", (plane + 5, 12, 12))
        solver = NumpyFdtd(model)
        solver.run(200)
        signals.append(solver.probe("probe"))
    assert np.abs(signals[1] - signals[0]).max() < 1e-12 * np.abs(signals[0]).max()


def test_h_of_a_plane_wave():
    """Along +x, h = Hy equals -Ez at the same place and time. It is recorded half a step later."""
    lines = [np.arange(n + 1) * MM for n in (120, 2, 2)]
    model = FdtdModel(*lines, boundaries=(("cpml",) * 2, ("pmc",) * 2, ("pec",) * 2))
    pulse = gaussian_pulse(model.dt, 400, 15e9)
    model.add_source("Ez", (30, slice(None), slice(0, -1)), pulse)
    model.add_probe("E", "Ez", (60, 1, 0))
    model.add_probe("h", "Hy", ([59, 60], 1, 0), weights=0.5)  # half a cell before and behind
    solver = NumpyFdtd(model)
    solver.run(400)
    e, h = solver.probe("E"), solver.probe("h")
    # Sample n is taken at the end of a step: E at (n + 1) dt, h at (n + 1/2) dt.
    h_at_time_of_e = (h[:-1] + h[1:]) / 2
    assert np.abs(h_at_time_of_e + e[:-1]).max() < 0.02 * np.abs(e).max()


def test_materials_around_an_edge_are_averaged_by_area():
    x = np.array([0.0, 1.0, 2.0]) * MM
    z = np.array([0.0, 1.0, 4.0]) * MM
    model = FdtdModel(x, x, z, boundaries="pmc")
    model.add_dielectric((0, 1), (0, 1), (0, 1 * MM), 5.0, conductivity=8.0)

    def materials(name, index):
        """Relative permittivity and conductivity that the coefficients of this edge stand for."""
        ca, cb = (coefficient[index] for coefficient in model.e_coefficients()[name])
        return (1 + ca) / (2 * cb) * C0 * model.dt, (1 - ca) / cb * epsilon_0 * C0

    in_surface = (1 * 5 + 3 * 1) / 4, (1 * 8 + 3 * 0) / 4
    assert materials("Ex", (0, 1, 1)) == pytest.approx(in_surface)
    assert materials("Ey", (1, 0, 1)) == pytest.approx(in_surface)
    assert materials("Ez", (1, 1, 0)) == pytest.approx((5, 8))  # entirely inside of a material
    assert materials("Ez", (1, 1, 1)) == pytest.approx((1, 0))


def test_invalid_models_are_rejected():
    line = np.arange(11) * MM
    with pytest.raises(ValueError, match="increasing"):
        FdtdModel(line[::-1], line, line)
    with pytest.raises(ValueError, match="thicker than the grid"):
        FdtdModel(line, line, line, boundaries="cpml", pml_cells=5)
    with pytest.raises(ValueError, match="among"):
        FdtdModel(line, line, line, boundaries="open")
    with pytest.raises(ValueError, match="at least one cell"):
        FdtdModel(line, line, line, boundaries="cpml", pml_cells=0)
    FdtdModel(line, line, line, boundaries="pec", pml_cells=0)  # it has no such layer
    model = FdtdModel(line, line, line, boundaries="pec")
    with pytest.raises(ValueError, match="at least 1"):
        model.add_dielectric((0, 1), (0, 1), (0, 1), 0.5)
    with pytest.raises(ValueError, match="none of them twice"):
        model.add_source("Ez", ([3, 3], 4, 5), np.ones(3))
    with pytest.raises(ValueError, match="outside of the grid"):
        model.add_source("Ey", (5, slice(None), 3), np.ones(3))


def test_a_box_that_the_grid_would_miss_is_rejected():
    """Else a trace narrower than a cell, or a range given as (high, low), would be left out."""
    line = np.arange(11) * MM
    model = FdtdModel(line, line, line, boundaries="pec")
    everywhere = (-np.inf, np.inf)
    for x in ((1.2 * MM, 1.8 * MM), (5 * MM, 2 * MM)):
        with pytest.raises(ValueError, match="no edge of the grid"):
            model.add_conductor(x, everywhere, everywhere)
    for x in ((1.6 * MM, 1.9 * MM), (5 * MM, 2 * MM)):
        with pytest.raises(ValueError, match="center of no cell"):
            model.add_dielectric(x, everywhere, everywhere, 4.2)
    assert not any(np.any(is_pec) for is_pec in model.is_pec.values())
    assert np.all(model.eps_r == 1)
    model.add_conductor((2 * MM, 2 * MM), everywhere, everywhere)  # a sheet has no thickness
    model.add_dielectric((1.2 * MM, 1.8 * MM), everywhere, everywhere, 4.2)  # one center
