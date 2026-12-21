"""Phase 1 validation. `analysis/phase1_validation.py` makes the full table.

Where the reference is exact, the tolerance is 0.01 %. Otherwise it is the accuracy quoted for the
formula plus 0.01 % for the solver.
"""

import numpy as np
import pytest

from pcbfield import formulas
from pcbfield.cross_section import CrossSection, Rect, microstrip, stripline
from pcbfield.grid import make_grid
from pcbfield.impedance import (
    error_order,
    extrapolate,
    mode_capacitances,
    solve_line,
    solve_pair,
)
from pcbfield.laplace import EPS0

EXACT = 1e-4


@pytest.mark.parametrize("w, eps_r", [(0.1, 1), (0.5, 1), (2, 4.2)])
def test_thin_stripline(w, eps_r):
    line = solve_line(stripline(w, 1, 0, eps_r))
    assert line.z0 == pytest.approx(formulas.stripline_exact(w, eps_r), rel=EXACT)
    assert line.eps_eff == pytest.approx(eps_r, rel=1e-9)


@pytest.mark.parametrize("w, s", [(0.5, 0.1), (0.35, 0.5)])
def test_thin_coupled_stripline(w, s):
    pair = solve_pair(stripline(w, 1, 0, 4.2, spacing=s))
    z_even, z_odd = formulas.coupled_stripline_exact(w, s, 4.2)
    assert pair.even.z0 == pytest.approx(z_even, rel=EXACT)
    assert pair.odd.z0 == pytest.approx(z_odd, rel=EXACT)
    assert pair.z_differential == pytest.approx(2 * z_odd, rel=EXACT)
    assert pair.z_common == pytest.approx(z_even / 2, rel=EXACT)


@pytest.mark.parametrize("w, t, eps_r", [(2, 0.05, 1), (2, 0.2, 1), (1, 0.2, 4.2)])
def test_thick_wide_stripline(w, t, eps_r):
    expected = formulas.stripline_wide_thick(w, t, eps_r)
    assert solve_line(stripline(w, 1, t, eps_r)).z0 == pytest.approx(expected, rel=EXACT)


def test_square_coax():
    section = CrossSection(Rect(0, 4, 0, 4), (Rect(1, 3, 1, 3),), ())
    grid = make_grid(section)
    grids = [grid, grid.refined(), grid.refined().refined()]
    c = extrapolate(*(mode_capacitances(section, g)[0, 0] for g in grids), error_order(section))
    assert c / EPS0 == pytest.approx(formulas.SQUARE_COAX_HALF, rel=EXACT)


@pytest.mark.parametrize("w, eps_r", [(0.1, 1), (4, 1), (0.5, 4.2), (2, 4.2), (4, 10.2)])
def test_thin_microstrip(w, eps_r):
    line = solve_line(microstrip(w, 1, 0, eps_r))
    z0, eps_eff = formulas.microstrip_hammerstad_jensen(w, 0, eps_r)
    assert line.eps_eff == pytest.approx(eps_eff, rel=0.002 + EXACT)
    # Z0 = Z_air / sqrt(eps_eff): 0.03 % for Z_air and half of 0.2 % for eps_eff.
    assert line.z0 == pytest.approx(z0, rel=(0.0003 if eps_r == 1 else 0.0013) + EXACT)


@pytest.mark.parametrize("w, s, eps_r", [(1, 0.2, 4.2), (2, 0.5, 4.2), (0.5, 3, 10.2)])
def test_thin_coupled_microstrip(w, s, eps_r):
    pair = solve_pair(microstrip(w, 1, 0, eps_r, spacing=s))
    even, odd = formulas.coupled_microstrip_kirschning_jansen(w, s, eps_r)
    assert pair.even.z0 == pytest.approx(even[0], rel=0.006 + EXACT)
    assert pair.even.eps_eff == pytest.approx(even[1], rel=0.007 + EXACT)
    assert pair.odd.z0 == pytest.approx(odd[0], rel=0.006 + EXACT)
    assert pair.odd.eps_eff == pytest.approx(odd[1], rel=0.005 + EXACT)


def test_result_does_not_depend_on_the_unit_of_length():
    in_mm = solve_line(microstrip(0.15, 0.092, 0.07, 4.2))
    in_m = solve_line(microstrip(0.15e-3, 0.092e-3, 0.07e-3, 4.2))
    assert in_m.z0 == pytest.approx(in_mm.z0, rel=1e-9)


def test_result_for_thick_copper_on_a_dielectric_does_not_depend_on_the_starting_grid():
    """There is no exact reference for this case. The result settles this quickly only if eps is
    averaged correctly at the interface and the extrapolation uses the right orders."""
    section = microstrip(1.5, 1, 0.75, 4.2, margin=10)
    default = solve_line(section)
    finer = solve_line(section, make_grid(section).refined())
    assert finer != default
    assert finer.z0 == pytest.approx(default.z0, rel=2e-5)
    assert finer.eps_eff == pytest.approx(default.eps_eff, rel=2e-5)


def test_grounded_and_open_walls_bracket_the_result():
    grounded = solve_line(microstrip(1, 1, 0, 4.2, margin=10, walls="ground"))
    open_walls = solve_line(microstrip(1, 1, 0, 4.2, margin=10, walls="open"))
    assert grounded.z0 < solve_line(microstrip(1, 1, 0, 4.2)).z0 < open_walls.z0


def test_wrong_number_of_traces_is_rejected():
    with pytest.raises(ValueError, match="use solve_pair"):
        solve_line(microstrip(1, 1, 0, 4.2, spacing=1))
    with pytest.raises(ValueError, match="use solve_line"):
        solve_pair(microstrip(1, 1, 0, 4.2))


def test_distant_traces_behave_like_single_traces():
    single = solve_line(microstrip(1, 1, 0.1, 4.2))
    pair = solve_pair(microstrip(1, 1, 0.1, 4.2, spacing=50))
    assert pair.even.z0 == pytest.approx(single.z0, rel=2e-3)
    assert pair.odd.z0 == pytest.approx(single.z0, rel=2e-3)
    assert pair.odd.z0 < single.z0 < pair.even.z0


def test_error_orders():
    assert error_order(stripline(1, 1, 0, 4.2)) == 1
    assert error_order(stripline(1, 1, 0.1, 4.2)) == pytest.approx(4 / 3)
    on_dielectric = microstrip(1, 1, 0.1, 4.2)
    assert error_order(on_dielectric, dielectric=False) == pytest.approx(4 / 3)
    # The exponent a = order / 2 has to solve eps_below cot(a pi) + eps_beside cot(a pi / 2) = 0.
    a = error_order(on_dielectric) / 2
    assert 4.2 / np.tan(a * np.pi) + 1 / np.tan(a * np.pi / 2) == pytest.approx(0, abs=1e-12)


def test_extrapolation_removes_both_error_terms():
    d = np.array([1.0, 0.5, 0.25])
    results = 7 + 0.3 * d**1.2 - 0.2 * d**2
    assert extrapolate(*results, 1.2) == pytest.approx(7, rel=1e-12)


def test_unequal_traces_have_no_even_and_odd_mode():
    base = microstrip(1, 1, 0, 4.2, spacing=1, margin=10)
    left, right = base.signals
    wider = Rect(right.x0, right.x1 + 1, right.y0, right.y1)
    with pytest.raises(ValueError, match="symmetric pair"):
        solve_pair(CrossSection(base.box, (left, wider), base.layers))
