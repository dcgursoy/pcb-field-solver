"""Properties the discrete solution must have up to rounding errors, whatever the grid.

Capacitances in F/m are so small that the default absolute tolerance of pytest.approx, 1e-12, would
accept errors of several percent. Hence abs=0.
"""

import numpy as np
import pytest

from pcbfield.cross_section import CrossSection, Layer, Rect, microstrip
from pcbfield.grid import Grid, make_grid
from pcbfield.laplace import EPS0, LaplaceSolver

WIDTH, HEIGHT = 3.0, 2.0


def plate_section(layers):
    """A plate that covers the top of a box with a grounded bottom. No field leaves the sides."""
    plate = Rect(0.0, WIDTH, HEIGHT, HEIGHT)
    box = Rect(0.0, WIDTH, 0.0, HEIGHT)
    return CrossSection(box, (plate,), layers, bottom="ground", top="open", sides="open")


@pytest.fixture
def irregular_grid():
    random = np.random.default_rng(seed=1)
    x = np.sort(np.concatenate([[0, WIDTH], random.uniform(0, WIDTH, 12)]))
    y = np.sort(np.concatenate([[0, 0.5, HEIGHT], random.uniform(0, HEIGHT, 12)]))
    return Grid(x, y)


def test_parallel_plates(irregular_grid):
    section = plate_section((Layer(0.0, HEIGHT, 4.2),))
    c = LaplaceSolver(section, irregular_grid).capacitance_matrix()
    assert c[0, 0] == pytest.approx(4.2 * EPS0 * WIDTH / HEIGHT, rel=1e-12, abs=0)


def test_two_dielectrics_in_series(irregular_grid):
    section = plate_section((Layer(0.0, 0.5, 10.0), Layer(0.5, HEIGHT, 2.0)))
    solver = LaplaceSolver(section, irregular_grid)
    expected = EPS0 * WIDTH / (0.5 / 10.0 + 1.5 / 2.0)
    assert solver.capacitance_matrix()[0, 0] == pytest.approx(expected, rel=1e-12, abs=0)
    # The voltage divides like that of two capacitors in series.
    at_interface = solver.potential([1.0])[:, np.flatnonzero(irregular_grid.y == 0.5)[0]]
    np.testing.assert_allclose(at_interface, (0.5 / 10.0) / (0.5 / 10.0 + 1.5 / 2.0), rtol=1e-12)


def test_dielectrics_can_be_replaced_by_air(irregular_grid):
    section = plate_section((Layer(0.0, 0.5, 10.0), Layer(0.5, HEIGHT, 2.0)))
    c = LaplaceSolver(section, irregular_grid, dielectric=False).capacitance_matrix()
    assert c[0, 0] == pytest.approx(EPS0 * WIDTH / HEIGHT, rel=1e-12, abs=0)


@pytest.fixture
def unequal_pair():
    base = microstrip(width=1.0, height=1.0, thickness=0.2, eps_r=4.2, spacing=0.5, margin=10)
    left, right = base.signals
    wider = Rect(right.x0, right.x1 + 1.0, right.y0, right.y1)
    return CrossSection(base.box, (left, wider), base.layers)


def test_capacitance_matrix_is_symmetric_with_negative_coupling(unequal_pair):
    c = LaplaceSolver(unequal_pair, make_grid(unequal_pair, 0.05)).capacitance_matrix()
    assert c[0, 1] == pytest.approx(c[1, 0], rel=1e-10, abs=0)
    assert c[0, 1] < 0 < c[0, 0] < c[1, 1]


def test_charges_add_up_to_zero_and_potential_stays_between_the_voltages(unequal_pair):
    solver = LaplaceSolver(unequal_pair, make_grid(unequal_pair, 0.05))
    potential = solver.potential([1.0, -2.0])
    charges = solver.charges(potential)
    assert abs(charges.sum()) < 1e-10 * np.abs(charges).max()
    assert potential.min() == -2.0
    assert potential.max() == 1.0


def test_edges_that_differ_by_little_more_than_rounding_are_treated_as_one():
    """The surface of the dielectric and the bottom of the trace, 3 parts in 10^8 apart."""
    exact = microstrip(width=1.0, height=1.0, thickness=0.2, eps_r=4.2, margin=5)
    (trace,) = exact.signals
    raised = Rect(trace.x0, trace.x1, trace.y0 + 3e-8, trace.y1)
    shifted = CrossSection(exact.box, (raised,), exact.layers)
    for refinements in range(3):
        c = []
        for section in (exact, shifted):
            grid = make_grid(section, finest=0.02)
            for _ in range(refinements):
                grid = grid.refined()
            c.append(LaplaceSolver(section, grid).capacitance_matrix()[0, 0])
        assert c[1] == pytest.approx(c[0], rel=1e-6, abs=0)


def test_conductors_that_touch_are_rejected():
    section = microstrip(width=1.0, height=1.0, thickness=0.0, eps_r=1.0, margin=5)
    touching = CrossSection(section.box, section.signals * 2, section.layers)
    with pytest.raises(ValueError, match="touches another"):
        LaplaceSolver(touching, make_grid(touching, 0.1))
