"""Step and TDR responses from S-parameters (Phase 4, design log D-029).

The time responses are synthesized from S, not simulated with a driver. A unit step with a Gaussian
edge goes in; its derivative is a Gaussian pulse of area 1, with the spectrum

    exp(-2 pi^2 sigma^2 f^2),

which at 20 GHz is 4.6e-4 for the edge of 80 ps used here. The response to the pulse is S times
that spectrum; its running integral is the response to the step. S is needed on f = n df from DC
up, with the exact value at DC: a run measures S only from some lowest frequency, and
fill_low_band fills the gap below it linearly from the DC value.

Cutting the spectrum at f_max changes the step response by at most about
(1 / pi) exp(-x) / x times the largest |S|, with x = 2 pi^2 sigma^2 f_max^2: 2e-5 for 80 ps and
20 GHz.
"""

import numpy as np
from scipy.special import erfc, erfinv

EDGE_RISE = 80e-12  # s, from 10 % to 90 %
# The 10 % and 90 % points of the edge lie sqrt(2) erfinv(0.8) sigma before and after its middle.
EDGE_SIGMA = EDGE_RISE / (2 * np.sqrt(2) * erfinv(0.8))  # 31.2 ps
# The middle of the edge lies this many sigma after the start of the record. Before the start the
# step has risen by (1/2) erfc(5 / sqrt(2)) = 2.9e-7, which the record leaves out.
EDGE_DELAY_SIGMAS = 5
STEP_POINTS = 8192  # time points of a record: 2.44 ps apart for df = 0.05 GHz


def gaussian_edge(t, sigma=EDGE_SIGMA):
    """Unit step whose edge is the integral of a Gaussian: 0 long before t = 0, 1/2 at t = 0."""
    return 0.5 * erfc(-np.asarray(t, dtype=float) / (np.sqrt(2) * sigma))


def _along_frequency(values, s):
    """values, one per frequency, shaped to multiply s, whose first axis is the frequency."""
    return np.reshape(values, (-1,) + (1,) * (np.ndim(s) - 1))


def _frequency_step(frequencies):
    """df of frequencies that are equally spaced and increasing; ValueError otherwise."""
    frequencies = np.asarray(frequencies, dtype=float)
    df = frequencies[1] - frequencies[0]
    if df <= 0 or not np.allclose(np.diff(frequencies), df, rtol=1e-9, atol=0):
        raise ValueError("the frequencies must be equally spaced, in increasing order")
    return df


def step_response(frequencies, s, *, sigma=EDGE_SIGMA, points=STEP_POINTS):
    """Response to a unit step with a Gaussian edge, from S at f = 0, df, 2 df, ... (D-029).

    s has the frequency as its first axis, for example (frequencies, 2, 2), and s[0] must be the
    value at DC. Above the last frequency the spectrum is zero. Returns (t, response): t is the time
    after the middle of the edge, and response[k] belongs to t[k], with the shape of s.

    The record is periodic with the period 1 / df, so every response must have died out within it.
    """
    frequencies = np.asarray(frequencies, dtype=float)
    s = np.asarray(s, dtype=complex)
    df = _frequency_step(frequencies)
    if frequencies[0] != 0:
        raise ValueError("the frequencies must start at DC")
    if len(frequencies) > points // 2:
        raise ValueError("the record needs more than twice as many points as frequencies")
    dt = 1 / (points * df)
    delay = EDGE_DELAY_SIGMAS * sigma
    omega = 2 * np.pi * frequencies
    pulse = np.exp(-((omega * sigma) ** 2) / 2 - 1j * omega * delay)
    # The running sum of samples, dt (x_0 + ... + x_k), is the integral of x from -dt/2 to
    # (k + 1/2) dt, except that it weights a wave exp(j omega t) by (omega dt / 2) /
    # sin(omega dt / 2), 1.004 at 20 GHz. np.sinc(f dt) = sin(omega dt / 2) / (omega dt / 2)
    # takes that out, so the sum is the exact integral of the band-limited derivative.
    derivative = s * _along_frequency(pulse * np.sinc(frequencies * dt), s)
    # irfft of a spectrum X_n gives x_k dt, with x the inverse Fourier transform at t = k dt.
    samples = np.fft.irfft(derivative, points, axis=0)
    response = np.cumsum(samples, axis=0)
    t = (np.arange(points) + 0.5) * dt - delay
    return t, response


def fill_low_band(frequencies, s, s_dc):
    """S from DC: the frequencies below the first measured one filled in linearly (D-029).

    frequencies are the measured ones, equally spaced by df and starting at a multiple of df. The
    missing points 0, df, ... get s_dc + (s[0] - s_dc) f / frequencies[0]. Returns
    (frequencies from DC, s from DC). s_dc = s[0] holds the lowest measured value down to DC.
    """
    frequencies = np.asarray(frequencies, dtype=float)
    s = np.asarray(s, dtype=complex)
    df = _frequency_step(frequencies)
    missing = int(round(frequencies[0] / df))
    if missing < 1 or not np.isclose(frequencies[0], missing * df, rtol=1e-9, atol=0):
        raise ValueError("the first measured frequency must be a whole multiple of df, above DC")
    low = np.arange(missing) * df
    weight = _along_frequency(low / frequencies[0], s)
    s_low = s_dc + (s[0] - s_dc) * weight
    return np.concatenate([low, frequencies]), np.concatenate([s_low, s])


def tdr_impedance(rho, z0):
    """Impedance Z0 (1 + rho) / (1 - rho) that a reflected step rho stands for, on a line of Z0.

    Exact for a step into a uniform line of another impedance; for a short discontinuity, such as a
    via, it is the usual TDR profile, smeared by the edge.
    """
    rho = np.asarray(rho)
    return z0 * (1 + rho) / (1 - rho)
