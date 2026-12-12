"""Published closed-form results, used only to check the field solvers.

"Exact" means exact for the idealized geometry (conformal mapping). The others are fits by their
authors to numerical or exact results and have errors of their own; `docs/design_log.md` (D-008)
lists them with their sources. All lengths are ratios to the height h of the dielectric of a
microstrip or to the distance b between the ground planes of a stripline.
"""

from math import cosh, exp, log, pi, sqrt, tanh

import numpy as np
from scipy.special import ellipk, ellipkm1

ETA0 = 376.730313412  # wave impedance of free space in ohm (CODATA 2022)
C0 = 299792458.0  # speed of light in m/s


# C / eps of a square conductor centered in a square shield of twice its side length. Exact
# (conformal mapping); value from Hakula, Rasila and Vuorinen, arXiv:0906.1261, table 3.
SQUARE_COAX_HALF = 10.23409256936805


def _elliptic_ratio(k):
    """K(k') / K(k) for the modulus k, with k'^2 = 1 - k^2. SciPy's functions take m = k^2."""
    return ellipk(1 - k**2) / ellipkm1(1 - k**2)


def stripline_exact(w, eps_r):
    """Z0 of a centered strip of zero thickness. Exact (Cohn 1954)."""
    return ETA0 / (4 * sqrt(eps_r)) * _elliptic_ratio(tanh(pi * w / 2))


def coupled_stripline_exact(w, s, eps_r):
    """(Z_even, Z_odd) of two centered strips of zero thickness. Exact (Cohn 1955)."""
    k_even = tanh(pi * w / 2) * tanh(pi * (w + s) / 2)
    k_odd = tanh(pi * w / 2) / tanh(pi * (w + s) / 2)
    z = ETA0 / (4 * sqrt(eps_r))
    return z * _elliptic_ratio(k_even), z * _elliptic_ratio(k_odd)


def stripline_wide_thick(w, t, eps_r):
    """Z0 of a centered strip of thickness t that is wide compared to its distance to the planes.

    Parallel plates plus the exact fringing field at the edge of a half-infinite plate (Cohn 1955).
    The only approximation is that the two edges do not influence each other.
    """
    r = 1 / (1 - t)
    fringe = (2 * r * log(r + 1) - (r - 1) * log(r**2 - 1)) / pi
    return ETA0 / (4 * sqrt(eps_r)) / (w * r + fringe)


def stripline_wheeler(w, t, eps_r):
    """Z0 of a centered strip of thickness t (Wheeler 1978)."""
    m = 2 / (1 + (2 / 3) * t / (1 - t))
    bracket = (t / (2 - t)) ** 2 + (t / (4 * pi) / (w + 1.1 * t)) ** m
    extra_width = t / pi * (1 - 0.5 * log(bracket))
    a = 8 / pi * (1 - t) / (w + extra_width)
    return ETA0 / (4 * pi * sqrt(eps_r)) * log(1 + a / 2 * (a + sqrt(a**2 + 6.27)))


def _microstrip_air(u):
    """Z0 of a microstrip of zero thickness without a dielectric (Hammerstad and Jensen 1980)."""
    f = 6 + (2 * pi - 6) * exp(-((30.666 / u) ** 0.7528))
    return ETA0 / (2 * pi) * log(f / u + sqrt(1 + (2 / u) ** 2))


def _microstrip_eps_eff(u, eps_r):
    a = 1 + log((u**4 + (u / 52) ** 2) / (u**4 + 0.432)) / 49 + log(1 + (u / 18.1) ** 3) / 18.7
    b = 0.564 * ((eps_r - 0.9) / (eps_r + 3)) ** 0.053
    return (eps_r + 1) / 2 + (eps_r - 1) / 2 * (1 + 10 / u) ** (-a * b)


def microstrip_hammerstad_jensen(w, t, eps_r):
    """(Z0, eps_eff) of a microstrip (Hammerstad and Jensen 1980)."""
    if t == 0:
        eps_eff = _microstrip_eps_eff(w, eps_r)
        return _microstrip_air(w) / sqrt(eps_eff), eps_eff
    # A thick strip acts like a thin one that is a little wider, by less if there is a dielectric.
    wider_air = t / pi * log(1 + 4 * exp(1) * tanh(sqrt(6.517 * w)) ** 2 / t)
    wider = wider_air * (1 + 1 / cosh(sqrt(eps_r - 1))) / 2
    z_air = _microstrip_air(w + wider)
    eps = _microstrip_eps_eff(w + wider, eps_r)
    return z_air / sqrt(eps), eps * (_microstrip_air(w + wider_air) / z_air) ** 2


def coupled_microstrip_kirschning_jansen(w, s, eps_r):
    """((Z_even, eps_even), (Z_odd, eps_odd)) of a pair of microstrips of zero thickness, at low
    frequency (Kirschning and Jansen 1984). The names are the usual ones, with u = w and g = s.
    """
    u, g = w, s
    z0, eps_eff = microstrip_hammerstad_jensen(u, 0, eps_r)

    v = u * (20 + g**2) / (10 + g**2) + g * exp(-g)
    eps_even = _microstrip_eps_eff(v, eps_r)

    a_o = 0.7287 * (eps_eff - (eps_r + 1) / 2) * (1 - exp(-0.179 * u))
    b_o = 0.747 * eps_r / (0.15 + eps_r)
    c_o = b_o - (b_o - 0.207) * exp(-0.414 * u)
    d_o = 0.593 + 0.694 * exp(-0.562 * u)
    eps_odd = ((eps_r + 1) / 2 + a_o - eps_eff) * exp(-c_o * g**d_o) + eps_eff

    q1 = 0.8695 * u**0.194
    q2 = 1 + 0.7519 * g + 0.189 * g**2.31
    q3 = 0.1975 + (16.6 + (8.4 / g) ** 6) ** -0.387 + log(g**10 / (1 + (g / 3.4) ** 10)) / 241
    q4 = 2 * q1 / q2 / (exp(-g) * u**q3 + (2 - exp(-g)) * u**-q3)
    q5 = 1.794 + 1.14 * log(1 + 0.638 / (g + 0.517 * g**2.43))
    q6 = 0.2305 + log(g**10 / (1 + (g / 5.8) ** 10)) / 281.3 + log(1 + 0.598 * g**1.154) / 5.1
    q7 = (10 + 190 * g**2) / (1 + 82.3 * g**3)
    q8 = exp(-6.5 - 0.95 * log(g) - (g / 0.15) ** 5)
    q9 = log(q7) * (q8 + 1 / 16.5)
    q10 = q4 - q5 / q2 * exp(q6 * log(u) / u**q9)

    z_air = z0 * sqrt(eps_eff)
    z_even = z_air / sqrt(eps_even) / (1 - z_air / ETA0 * q4)
    z_odd = z_air / sqrt(eps_odd) / (1 - z_air / ETA0 * q10)
    return (z_even, eps_even), (z_odd, eps_odd)


def microstrip_dispersion_kirschning_jansen(w, eps_r, eps_eff_0, f_h):
    """eps_eff of a microstrip of zero thickness at a frequency (Kirschning and Jansen 1982).

    eps_eff_0 is the value at low frequency, which the formula takes as given. f_h is the frequency
    times the height of the dielectric, in Hz m; it may be an array. The authors' fit is in f h in
    GHz cm; this is the form in GHz mm of the Qucs documentation. Outside the range quoted for it
    there (D-019), 0.1 <= w <= 100, 1 <= eps_r <= 20 and h / lambda_0 <= 0.13, it raises ValueError.
    """
    f_h = np.asarray(f_h, dtype=float)
    if not 0.1 <= w <= 100 or not 1 <= eps_r <= 20:
        raise ValueError(f"w = {w} or eps_r = {eps_r} is outside the range of the formula")
    if not 1 <= eps_eff_0 <= eps_r:
        raise ValueError(f"eps_eff_0 = {eps_eff_0} is not between 1 and eps_r = {eps_r}")
    # f h / c is h / lambda_0. The allowed range is tested, so that a NaN, which fails every
    # comparison, raises too.
    if not np.all((f_h >= 0) & (f_h / C0 <= 0.13)):
        raise ValueError("h / lambda_0 is outside 0 to 0.13, the range of the formula")
    u, fn = w, f_h * 1e-6  # fn in GHz mm
    p1 = 0.27488 + (0.6315 + 0.525 / (1 + 0.0157 * fn) ** 20) * u - 0.065683 * np.exp(-8.7513 * u)
    p2 = 0.33622 * (1 - np.exp(-0.03442 * eps_r))
    p3 = 0.0363 * np.exp(-4.6 * u) * (1 - np.exp(-((fn / 38.7) ** 4.97)))
    p4 = 1 + 2.751 * (1 - np.exp(-((eps_r / 15.916) ** 8)))
    p = p1 * p2 * ((0.1844 + p3 * p4) * fn) ** 1.5763
    return eps_r - (eps_r - eps_eff_0) / (1 + p)
