"""The reference formulas against values from two separate transcriptions of each formula.

The transcriptions were made without sight of this code, from different published sources and
open-source calculators. They agree with each other to all digits given here. The exception is
stripline_wide_thick: its values are from a separate numerical integration of the conformal map.
"""

import pytest

from pcbfield import formulas


@pytest.mark.parametrize(
    "w, eps_r, z0", [(0.1, 1, 194.226254743), (0.5, 1, 100.432450785), (2, 4.2, 18.8247818564)]
)
def test_stripline_exact(w, eps_r, z0):
    assert formulas.stripline_exact(w, eps_r) == pytest.approx(z0, rel=1e-8)


@pytest.mark.parametrize(
    "w, s, eps_r, z_even, z_odd",
    [(0.5, 0.1, 1, 122.885665241, 69.8660907529), (0.35, 0.2, 4.2, 70.3834341356, 45.3950161709)],
)
def test_coupled_stripline_exact(w, s, eps_r, z_even, z_odd):
    expected = pytest.approx((z_even, z_odd), rel=1e-8)
    assert formulas.coupled_stripline_exact(w, s, eps_r) == expected


@pytest.mark.parametrize(
    "w, t, eps_r, z0", [(0.5, 0.05, 1, 90.1811500531), (1, 0.2, 4.2, 23.5381550521)]
)
def test_stripline_wheeler(w, t, eps_r, z0):
    assert formulas.stripline_wheeler(w, t, eps_r) == pytest.approx(z0, rel=1e-8)


@pytest.mark.parametrize("t, z0", [(0.05, 35.8866366124), (0.2, 29.5141069269)])
def test_stripline_wide_thick(t, z0):
    assert formulas.stripline_wide_thick(2, t, 1) == pytest.approx(z0, rel=1e-8)


def test_wide_thick_stripline_approaches_the_exact_result_for_a_thin_strip():
    thin = formulas.stripline_wide_thick(2, 1e-9, 1)
    assert thin == pytest.approx(formulas.stripline_exact(2, 1), rel=1e-5)


@pytest.mark.parametrize(
    "w, t, eps_r, z0, eps_eff",
    [
        (0.1, 0, 1, 262.7584297191, 1),
        (1, 0, 4.2, 72.4941478317, 3.0412507560),
        (4, 0, 10.2, 20.5386593704, 7.8981780348),
        (1, 0.1, 4.2, 69.2309946255, 2.9356146205),
        (1.5, 0.75, 4.2, 50.7587374387, 2.8282491390),
    ],
)
def test_microstrip_hammerstad_jensen(w, t, eps_r, z0, eps_eff):
    expected = pytest.approx((z0, eps_eff), rel=1e-8)
    assert formulas.microstrip_hammerstad_jensen(w, t, eps_r) == expected


@pytest.mark.parametrize(
    "w, s, eps_r, even, odd",
    [
        (1, 0.2, 4.2, (94.1493521437, 3.22820034823), (44.6110879158, 2.68173658447)),
        (0.5, 0.1, 4.2, (138.06894512, 3.0590517767), (47.498368522, 2.6276864027)),
        (2, 0.5, 4.2, (58.1209926117, 3.43132042119), (39.2634116479, 2.84941251955)),
        (0.5, 3, 10.2, (67.2287510274, 6.78034635965), (63.3136490579, 6.21316645281)),
    ],
)
def test_coupled_microstrip_kirschning_jansen(w, s, eps_r, even, odd):
    result = formulas.coupled_microstrip_kirschning_jansen(w, s, eps_r)
    assert result[0] == pytest.approx(even, rel=1e-8)
    assert result[1] == pytest.approx(odd, rel=1e-8)
