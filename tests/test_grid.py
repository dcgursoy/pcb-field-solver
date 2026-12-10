import numpy as np
import pytest

from pcbfield.cross_section import microstrip
from pcbfield.grid import make_grid

FINEST, GROWTH = 0.01, 1.3


@pytest.fixture
def section():
    # Dimensions without a common divisor, so a uniform grid could not match all of them.
    return microstrip(width=0.137, height=0.092, thickness=0.07, eps_r=4.2, spacing=0.11, margin=20)


@pytest.fixture
def grid(section):
    return make_grid(section, FINEST, GROWTH)


def test_grid_has_a_line_on_every_edge(section, grid):
    for signal in section.signals:
        for lines, edges in ((grid.x, (signal.x0, signal.x1)), (grid.y, (signal.y0, signal.y1))):
            for edge in edges:
                assert np.abs(lines - edge).min() < 1e-9 * FINEST


def test_grid_spans_the_box(section, grid):
    assert [grid.x[0], grid.x[-1]] == pytest.approx([section.box.x0, section.box.x1])
    assert [grid.y[0], grid.y[-1]] == pytest.approx([section.box.y0, section.box.y1], abs=1e-12)


def test_cells_grow_gradually_from_the_finest_size(grid):
    for lines in (grid.x, grid.y):
        cells = np.diff(lines)
        assert np.all(cells > 0)
        assert cells.min() <= FINEST
        ratio = cells[1:] / cells[:-1]
        assert np.maximum(ratio, 1 / ratio).max() < 2.5


def test_cells_next_to_conductor_edges_are_fine(section, grid):
    cells = np.diff(grid.x)
    for signal in section.signals:
        for edge in (signal.x0, signal.x1):
            i = np.abs(grid.x - edge).argmin()
            assert max(cells[i - 1], cells[i]) <= FINEST * (1 + 1e-9)


def test_refined_grid_halves_every_cell(grid):
    refined = grid.refined()
    np.testing.assert_allclose(np.diff(refined.x)[::2], np.diff(grid.x) / 2)
    np.testing.assert_allclose(refined.y[::2], grid.y)
