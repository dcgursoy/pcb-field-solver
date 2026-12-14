"""Step and TDR responses from S (Phase 4), against exact time-domain answers (test T16)."""

import numpy as np
import pytest
from scipy.special import erfc, erfcx

from pcbfield.fdtd_model import C0
from pcbfield.line_cases import line_s_parameters
from pcbfield.time_domain import (
    EDGE_RISE,
    EDGE_SIGMA,
    fill_low_band,
    gaussian_edge,
    step_response,
    tdr_impedance,
)

MM = 1e-3
DF = 0.05e9
FREQUENCIES = np.arange(401) * DF  # 0 to 20 GHz, the band of D-029
MEASURED = FREQUENCIES[5:]  # from 0.25 GHz, the lowest frequency a via run measures
THROUGH = np.array([[0, 1], [1, 0]])  # S at DC of a device that is a plain wire there


def test_edge_rises_in_80_ps():
    """The 10 % and 90 % points of the edge are 80 ps apart, and its middle is at t = 0."""
    t = np.array([-1, 0, 1]) * EDGE_RISE / 2
    np.testing.assert_allclose(gaussian_edge(t), [0.1, 0.5, 0.9], rtol=1e-12)
    assert EDGE_SIGMA == pytest.approx(31.21e-12, abs=0.01e-12)


def test_tdr_impedance_of_a_step_into_another_line():
    """A step from 50 ohm into 75 ohm reflects 0.2, into 25 ohm -1/3."""
    np.testing.assert_allclose(tdr_impedance([0.2, -1 / 3, 0.0], 50.0), [75.0, 25.0, 50.0])


@pytest.mark.parametrize("delay", [0.0, 0.1e-9, 1.234567e-9])
def test_step_response_of_a_delay_is_the_delayed_edge(delay):
    """S = exp(-j omega T) moves the edge by T, at every time point of the record."""
    s = np.exp(-2j * np.pi * FREQUENCIES * delay)
    t, response = step_response(FREQUENCIES, s)
    assert t[1] - t[0] == pytest.approx(1 / (8192 * DF), rel=1e-12)
    assert np.max(abs(response - gaussian_edge(t - delay))) <= 2e-5


def reflection_series(t, rho, delay):
    """Step response of S11 of a line Z of one-way delay `delay`, between resistors R.

    rho = (Z - R) / (Z + R).

    S11 = rho (1 - x) / (1 - rho^2 x) with x = exp(-2 j omega delay) is
    rho + sum over k >= 1 of rho^(2k - 1) (rho^2 - 1) x^k: each term a step, delayed by 2 k delay.
    The sum stops where a term falls below 1e-12.
    """
    response = rho * gaussian_edge(t)
    k = 1
    while abs(rho ** (2 * k - 1) * (rho**2 - 1)) >= 1e-12:
        assert 2 * k * delay < t[-1]  # the term lies in the record
        response = response + rho ** (2 * k - 1) * (rho**2 - 1) * gaussian_edge(t - 2 * k * delay)
        k += 1
    return response


def transmission_series(t, rho, delay):
    """Step response of S21 of the same line.

    S21 = (1 - rho^2) y / (1 - rho^2 y^2) with y = exp(-j omega delay) is the sum over k >= 0 of
    (1 - rho^2) rho^(2k) y^(2k + 1).
    """
    response = np.zeros_like(t)
    k = 0
    while abs((1 - rho**2) * rho ** (2 * k)) >= 1e-12:
        assert (2 * k + 1) * delay < t[-1]
        response = response + (1 - rho**2) * rho ** (2 * k) * gaussian_edge(t - (2 * k + 1) * delay)
        k += 1
    return response


# Synthetic modes without dispersion, like those of the L1 pair at s = w: (Z, eps_eff).
EVEN = (62.0, 3.05)
ODD = (41.0, 2.62)


@pytest.mark.parametrize("length", [10 * MM, 100 * MM])
@pytest.mark.parametrize("reference", [50.0, np.sqrt(EVEN[0] * ODD[0]), 30.0])
def test_crosstalk_steps_match_the_exact_series(length, reference):
    """T16a: NEXT, FEXT and through of a coupled pair, from S of its modes, against exact steps.

    Each mode is a line of Z_m and delay T_m = length sqrt(eps_m) / c between the terminations R.
    Its S11 and S21 are finite series of delayed steps (reflection_series, transmission_series).
    The pair's NEXT, FEXT and through are (S_e - S_o) / 2 of S11 and S21, and (S_e + S_o) / 2 of
    S21 (design log, D-030). The pipeline must give them within 1e-4 of the step over the whole
    record of 20 ns.
    """
    t = None
    modes = {}
    for name, (z, eps) in (("even", EVEN), ("odd", ODD)):
        s = line_s_parameters(FREQUENCIES, z, eps, length, reference)
        rho, delay = (z - reference) / (z + reference), length * np.sqrt(eps) / C0
        t, response = step_response(FREQUENCIES, np.stack([s[:, 0, 0], s[:, 1, 0]], axis=1))
        exact = np.stack([reflection_series(t, rho, delay), transmission_series(t, rho, delay)], 1)
        modes[name] = response, exact
    (even, even_exact), (odd, odd_exact) = modes["even"], modes["odd"]
    near_end, far_end, through = (
        (even - odd)[:, 0] / 2,
        (even - odd)[:, 1] / 2,
        (even + odd)[:, 1] / 2,
    )
    exact_near = (even_exact - odd_exact)[:, 0] / 2
    exact_far = (even_exact - odd_exact)[:, 1] / 2
    exact_through = (even_exact + odd_exact)[:, 1] / 2

    assert np.max(abs(exact_near)) > 0.05  # NEXT and FEXT are really there
    assert np.max(abs(exact_far)) > 1e-3
    assert np.max(abs(near_end - exact_near)) <= 1e-4
    assert np.max(abs(far_end - exact_far)) <= 1e-4
    assert np.max(abs(through - exact_through)) <= 1e-4


def delayed_exponential(t, tau, sigma=EDGE_SIGMA):
    """exp(-t / tau) for t > 0, smoothed by the Gaussian of the edge.

    tau times the exponentially modified Gaussian: the convolution of the Gaussian pulse of area 1
    with exp(-t / tau) u(t) is (1/2) exp(sigma^2 / (2 tau^2) - t / tau) erfc(x), with
    x = (sigma^2 / tau - t) / (sqrt(2) sigma). For x >= 0, erfc(x) = erfcx(x) exp(-x^2) and the
    exponents add up to -t^2 / (2 sigma^2), which keeps the numbers finite.
    """
    x = (sigma**2 / tau - t) / (np.sqrt(2) * sigma)
    result = np.empty_like(t)
    early = x >= 0
    result[early] = 0.5 * erfcx(x[early]) * np.exp(-(t[early] ** 2) / (2 * sigma**2))
    late = ~early
    result[late] = 0.5 * np.exp(sigma**2 / (2 * tau**2) - t[late] / tau) * erfc(x[late])
    return result


Z0 = 50.0
SHUNT_C = 0.3e-12
SERIES_L = 0.3e-9


def shunt_c(s):
    """S11 and S21 of a shunt C between lines of Z0: S11 = -s tau / (1 + s tau), tau = C Z0 / 2."""
    s11 = -s * SHUNT_C * Z0 / (2 + s * SHUNT_C * Z0)
    return s11, 1 + s11


def series_l(s):
    """S11 and S21 of a series L between lines of Z0: S11 = s tau / (1 + s tau), tau = L / 2 Z0."""
    s11 = s * SERIES_L / (2 * Z0 + s * SERIES_L)
    return s11, 1 - s11


@pytest.mark.parametrize(
    ("device", "tau", "sign"),
    [(shunt_c, SHUNT_C * Z0 / 2, -1), (series_l, SERIES_L / (2 * Z0), 1)],
    ids=["shunt C", "series L"],
)
def test_tdr_of_a_shunt_c_and_a_series_l(device, tau, sign):
    """T16b: the TDR of a lumped C or L, measured from 0.25 GHz and filled in down to DC.

    A step into S11 = +-s tau / (1 + s tau) reflects +-exp(-t / tau) u(t), smoothed by the edge
    (delayed_exponential). S is sampled at the frequencies a via run measures and filled in from
    S(0) of a plain wire (fill_low_band). The step response of S11 must match within 2e-4 over the
    whole record.
    """
    s11, s21 = device(2j * np.pi * MEASURED)
    s_measured = np.stack([np.stack([s11, s21], -1), np.stack([s21, s11], -1)], -2)
    frequencies, s_full = fill_low_band(MEASURED, s_measured, THROUGH)
    np.testing.assert_array_equal(frequencies, FREQUENCIES)

    t, response = step_response(frequencies, s_full)
    rho = response[:, 0, 0]
    exact = sign * delayed_exponential(t, tau)
    assert np.max(abs(exact)) > 0.03  # the reflection is really there: 0.093 and 0.038
    assert np.max(abs(rho - exact)) <= 2e-4


def test_fill_low_band_is_linear_from_the_dc_value():
    s = np.stack([np.full(len(MEASURED), 0.5 + 0.2j), np.linspace(1, 2, len(MEASURED))], axis=1)
    frequencies, filled = fill_low_band(MEASURED, s, np.array([0.1, 1.0]))
    np.testing.assert_allclose(frequencies[:6], np.arange(6) * DF, rtol=1e-12)
    np.testing.assert_allclose(filled[:6, 0], 0.1 + (0.4 + 0.2j) * np.arange(6) / 5, rtol=1e-12)
    np.testing.assert_allclose(filled[:6, 1], 1.0, rtol=1e-12)
    np.testing.assert_array_equal(filled[5:], s)
    _, held = fill_low_band(MEASURED, s, s[0])  # the lowest measured value held down to DC
    np.testing.assert_array_equal(held[:6], np.repeat(s[:1], 6, axis=0))


def test_step_response_and_fill_check_their_frequencies():
    with pytest.raises(ValueError, match="start at DC"):
        step_response(MEASURED, np.ones(len(MEASURED)))
    with pytest.raises(ValueError, match="equally spaced"):
        step_response(FREQUENCIES[[0, 1, 3]], np.ones(3))
    with pytest.raises(ValueError, match="twice as many points"):
        step_response(FREQUENCIES, np.ones(len(FREQUENCIES)), points=800)
    with pytest.raises(ValueError, match="whole multiple of df"):
        fill_low_band(MEASURED + DF / 2, np.ones(len(MEASURED)), 0.0)
    with pytest.raises(ValueError, match="whole multiple of df"):
        fill_low_band(FREQUENCIES, np.ones(len(FREQUENCIES)), 0.0)
