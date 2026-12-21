"""The reference formulas against values from two separate transcriptions of each formula.

The transcriptions were made without sight of this code, from different published sources and
open-source calculators. They agree with each other to all digits given here. The exception is
stripline_wide_thick: its values are from a separate numerical integration of the conformal map.
"""

import numpy as np
import pytest

from pcbfield import formulas

C0 = formulas.C0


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


def test_the_error_of_the_wide_formula_falls_as_the_field_under_the_strip_evens_out():
    """The formula neglects that the two edges influence each other.

    Between the strip and a plane, h = 1/2 away without thickness, that falls as exp(-pi w / h).
    At w = 1 the formula is 0.010 % low. This bounds its error for w = 1, t = 0.2
    (analysis/phase1_validation.py), where exp(-pi w / h) with h = 0.4 is five times smaller.
    """

    def error(w):
        return formulas.stripline_wide_thick(w, 1e-12, 1) / formulas.stripline_exact(w, 1) - 1

    assert error(1) == pytest.approx(-1.0e-4, rel=0.05)
    assert error(1.5) / error(1) == pytest.approx(np.exp(-np.pi * 0.5 / 0.5), rel=0.4)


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


# Kirschning and Jansen's dispersion of eps_eff (1982). The values are from transcriptions of two
# sources: wcalc (libwcalc/microstrip.c), which keeps the authors' f h in GHz cm and writes the
# result as (eps_eff_0 + eps_r P) / (1 + P), and scikit-rf (skrf/media/mline.py), in GHz mm as the
# Qucs documentation. The two agree to 2e-16 (D-019).


@pytest.mark.parametrize(
    "w, eps_r, eps_eff_0, f, h, eps_eff",
    [
        (1.0, 10.2, 6.8, 20e9, 0.254e-3, 7.085183855184629),
        (1.0, 10.2, 6.8, 5e9, 0.254e-3, 6.84272317973469),
        (0.15 / 0.092, 4.2, 3.2, 20e9, 0.092e-3, 3.21451870003197),
        (0.1, 2.2, 1.8, 40e9, 0.5e-3, 1.8226669994970088),
        (10.0, 20.0, 17.0, 30e9, 1.0e-3, 19.827104598689186),
        (100.0, 4.2, 4.1, 10e9, 0.2e-3, 4.146278861651306),
        (0.5, 9.8, 6.0, 60e9, 0.6e-3, 8.024842777133887),
    ],
)
def test_kirschning_jansen_dispersion(w, eps_r, eps_eff_0, f, h, eps_eff):
    result = formulas.microstrip_dispersion_kirschning_jansen(w, eps_r, eps_eff_0, f * h)
    assert result == pytest.approx(eps_eff, rel=1e-12)


def test_dispersion_starts_at_eps_eff_0_and_rises_toward_eps_r():
    f_h = np.linspace(0, 0.13 * C0, 200)
    eps_eff = formulas.microstrip_dispersion_kirschning_jansen(1.0, 10.2, 6.8, f_h)
    assert eps_eff[0] == 6.8
    assert np.all(np.diff(eps_eff) > 0)
    assert np.all(eps_eff < 10.2)


def test_an_array_of_frequencies_gives_the_values_of_each_frequency():
    f_h = np.array([1e9, 7e9, 20e9]) * 0.254e-3
    together = formulas.microstrip_dispersion_kirschning_jansen(1.0, 10.2, 6.8, f_h)
    apart = [formulas.microstrip_dispersion_kirschning_jansen(1.0, 10.2, 6.8, x) for x in f_h]
    assert together == pytest.approx(apart, rel=1e-15)


@pytest.mark.parametrize(
    "w, eps_r, eps_eff_0, f_h",
    [
        (0.09, 4.2, 3.0, 1e6),  # w below 0.1
        (101, 4.2, 4.1, 1e6),  # w above 100
        (1, 0.9, 0.9, 1e6),  # eps_r below 1 (so eps_eff_0 is below 1 too)
        (1, 21, 15, 1e6),  # eps_r above 20
        (1, 4.2, 4.3, 1e6),  # eps_eff_0 above eps_r
        (1, 4.2, 0.99, 1e6),  # eps_eff_0 below 1
        (1, 4.2, 3.0, -1.0),  # negative frequency
        (1, 4.2, 3.0, 0.131 * C0),  # h / lambda_0 above 0.13
        (1, 4.2, 3.0, [1e6, 0.131 * C0]),  # one frequency of an array out of range
        (1, 4.2, 3.0, float("nan")),  # not a number: every comparison with it is False
    ],
)
def test_dispersion_outside_the_quoted_range_raises(w, eps_r, eps_eff_0, f_h):
    with pytest.raises(ValueError):
        formulas.microstrip_dispersion_kirschning_jansen(w, eps_r, eps_eff_0, f_h)


def test_dispersion_accepts_the_edges_of_the_quoted_range():
    for w, eps_r in [(0.1, 1.0), (100, 20.0)]:
        formulas.microstrip_dispersion_kirschning_jansen(w, eps_r, eps_r, 0.13 * C0)


def test_the_dispersion_of_the_md_case_is_large_enough_for_t11():
    """T11 needs a rise of at least 2 % by 20 GHz on eps_r 10.2, h 0.254 mm and w = h (D-019).

    eps_eff_0 here is Hammerstad and Jensen's; T11 itself starts from the FDTD's static value.
    """
    _, eps_eff_0 = formulas.microstrip_hammerstad_jensen(1.0, 0, 10.2)
    eps_eff = formulas.microstrip_dispersion_kirschning_jansen(
        1.0, 10.2, eps_eff_0, 20e9 * 0.254e-3
    )
    assert eps_eff / eps_eff_0 - 1 >= 0.02
