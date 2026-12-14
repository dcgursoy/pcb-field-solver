"""Waves on the ports of a line model, and S-parameters from them (Phase 3).

A port is a uniform piece of line in front of the device under test (DUT). Along it, at one
frequency, voltage and current are the sum of two waves:

    V(u) = A exp(-gamma u) + B exp(+gamma u),     i(u) = (A exp(-gamma u) - B exp(+gamma u)) / Zc.

u is the distance along the line toward the DUT, measured from a reference plane, and i is the
current toward the DUT. A is the wave that runs toward the DUT and B the wave that comes back.

On the grid of the solver this holds exactly, not only for small steps. The grid turns the line into
a chain of cells: V at the planes z_k, I half a step further at z_k + dz/2, and

    V_k - V_(k+1) = j omega~ L dz I_(k+1/2),     I_(k-1/2) - I_(k+1/2) = j omega~ C dz V_k.

Its solutions are the two waves above, taken at the planes for V and at the half steps for I, with
the grid's own gamma and Zc (fdtd_theory explains omega~). fit_port finds gamma, A, B and Zc from
several planes, so the waves are separated and whatever terminates the line does not enter Zc and
gamma. The S-parameters then follow from one run per port (s_from_runs).
"""

from dataclasses import dataclass

import numpy as np

from pcbfield.fdtd_model import C0
from pcbfield.fdtd_theory import corrected_eps_eff

# beta times the spacing of the planes must lie between these (design log, D-013). Below the lower
# limit neighbouring planes see nearly the same voltage, and noise in V is amplified about
# 1 / (beta spacing)^2 times in beta. At beta spacing = pi the two waves take the same values at
# every plane and cannot be told apart.
MIN_BETA_SPACING = 0.1
MAX_BETA_SPACING = 0.8 * np.pi

# A larger relative misfit at a frequency means that more than one wave pair is on the line there,
# for example a second mode: the fit is then not valid at that frequency.
RESIDUAL_LIMIT = 1e-3


@dataclass(frozen=True)
class PortFit:
    """The two waves on one port, at each frequency.

    forward (A) and backward (B) are the voltages of the waves at the reference plane.
    """

    frequencies: np.ndarray  # Hz
    gamma: np.ndarray  # 1/m, of exp(-gamma u); Im gamma > 0
    forward: np.ndarray  # V
    backward: np.ndarray  # V
    zc: np.ndarray  # ohm
    eps_eff_raw: np.ndarray  # -(c gamma / omega)^2, still with the dispersion of the grid
    eps_eff_corrected: np.ndarray  # without it (fdtd_theory.corrected_eps_eff)
    residual_v: np.ndarray  # |V - fit| / |V| over the planes
    residual_i: np.ndarray  # the same for the current

    @property
    def valid(self):
        return np.maximum(self.residual_v, self.residual_i) <= RESIDUAL_LIMIT

    @property
    def reflection(self):
        """B / A at the reference plane."""
        return self.backward / self.forward

    @property
    def incident(self):
        """Pseudo-wave a = A / sqrt(Zc) into the DUT (design log, D-014)."""
        return self.forward / np.sqrt(self.zc)

    @property
    def scattered(self):
        """Pseudo-wave b = B / sqrt(Zc) out of the DUT."""
        return self.backward / np.sqrt(self.zc)


def plane_spacing(beta_min, beta_max, dz, *, min_beta_spacing=MIN_BETA_SPACING):
    """Largest multiple of dz whose beta spacing stays at most MAX_BETA_SPACING at beta_max.

    beta_max must be an upper bound of beta in the band, for example the grid's beta with eps_r of
    the densest dielectric. Raises ValueError if beta_min times the spacing is below
    min_beta_spacing: the band is then too wide for one set of equally spaced planes. A smaller
    min_beta_spacing than the default lets one set of planes reach further down in frequency, at
    the cost of a fit that is more sensitive to noise there (design log, D-029).
    """
    steps = int(np.floor(MAX_BETA_SPACING / (beta_max * dz)))
    spacing = steps * dz
    if beta_min * spacing < min_beta_spacing:
        raise ValueError(
            f"no plane spacing fits beta from {beta_min:.4g} to {beta_max:.4g} rad/m: beta times "
            f"the spacing must stay between {min_beta_spacing} and {MAX_BETA_SPACING:.4g}"
        )
    return spacing


def propagation_constant(voltage, spacing):
    """gamma at each frequency from V at equally spaced planes, rows of voltage = planes.

    Any sum of the two waves obeys V_(p-1) + V_(p+1) = 2 cosh(gamma spacing) V_p at every inner
    plane p. cosh(gamma spacing) is the least squares solution of these equations, so there is no
    iteration and no starting value.
    """
    v = np.asarray(voltage, dtype=complex)
    inner = v[1:-1]
    outer = v[:-2] + v[2:]
    cosh = np.sum(outer * np.conj(inner), axis=0) / (2 * np.sum(abs(inner) ** 2, axis=0))
    gamma = np.arccosh(cosh) / spacing
    # cosh is even, so -gamma fits as well. The forward wave runs toward +u: Im gamma > 0. On a
    # lossless line, noise can make Re gamma slightly negative; it is kept as it is.
    return np.where(gamma.imag < 0, -gamma, gamma)


def split_waves(voltage, u, gamma):
    """A and B at each frequency: least squares of V_p = A exp(-gamma u_p) + B exp(+gamma u_p)."""
    forward = np.empty(len(gamma), dtype=complex)
    backward = np.empty(len(gamma), dtype=complex)
    for n, g in enumerate(gamma):
        waves = np.column_stack([np.exp(-g * u), np.exp(g * u)])
        (forward[n], backward[n]), *_ = np.linalg.lstsq(waves, voltage[:, n], rcond=None)
    return forward, backward


def fit_port(
    frequencies,
    voltage,
    voltage_z,
    current,
    current_z,
    *,
    reference_z,
    direction,
    dz,
    dt,
    min_beta_spacing=MIN_BETA_SPACING,
):
    """Waves on a port from V and I spectra at several planes (design log, D-013).

    voltage[p, n] is V at the plane voltage_z[p] and frequency n, current[p, n] the current toward
    +z at current_z[p]. The spectra must belong to the same instants (signals.probe_offset). On the
    Yee grid the current of plane p is half a step further: current_z = voltage_z + dz / 2.

    The planes must be equally spaced, at least four, in increasing z. direction is +1 if the DUT
    lies at larger z than the planes, -1 if at smaller z. u = direction (z - reference_z) is the
    distance toward the DUT. dz and dt are the steps of the grid, for eps_eff_corrected.

    Raises ValueError if the fitted beta times the plane spacing leaves
    min_beta_spacing..MAX_BETA_SPACING at any frequency. min_beta_spacing may be lowered below
    MIN_BETA_SPACING for a band that reaches low frequencies (design log, D-029). The fit can only
    see beta spacing up to pi: beyond, the planes sample the forward wave exactly like a backward
    wave of 2 pi / spacing - beta. The waves then come out swapped and Zc with a negative real part,
    -Zc exp(+-j pi dz / spacing) if one wave dominates. No passive line has Re Zc <= 0, so the fit
    raises then too. plane_spacing keeps beta spacing below pi in the first place.
    """
    frequencies = np.asarray(frequencies, dtype=float)
    voltage = np.asarray(voltage, dtype=complex)
    voltage_z = np.asarray(voltage_z, dtype=float)
    if direction not in (1, -1):
        raise ValueError("direction must be +1 or -1")
    if len(voltage_z) < 4:
        raise ValueError("the fit needs at least four planes")
    steps = np.diff(voltage_z)
    spacing = (voltage_z[-1] - voltage_z[0]) / (len(voltage_z) - 1)
    if spacing <= 0 or not np.allclose(steps, spacing, rtol=1e-9, atol=0):
        raise ValueError("the planes must be equally spaced, in increasing z")

    gamma = propagation_constant(voltage, spacing)
    beta_spacing = gamma.imag * spacing
    if np.any(beta_spacing < min_beta_spacing) or np.any(beta_spacing > MAX_BETA_SPACING):
        raise ValueError(
            f"beta times the plane spacing goes from {beta_spacing.min():.4g} to "
            f"{beta_spacing.max():.4g}, outside {min_beta_spacing} to {MAX_BETA_SPACING:.4g}"
        )

    u = direction * (voltage_z - reference_z)
    forward, backward = split_waves(voltage, u, gamma)

    # The current toward the DUT, i = Y (A exp(-gamma u) - B exp(gamma u)): least squares for Y.
    i = direction * np.asarray(current, dtype=complex)
    u_i = direction * (np.asarray(current_z, dtype=float)[:, None] - reference_z)
    shape = forward * np.exp(-gamma * u_i) - backward * np.exp(gamma * u_i)
    admittance = np.sum(np.conj(shape) * i, axis=0) / np.sum(abs(shape) ** 2, axis=0)
    if np.any(admittance.real <= 0):
        raise ValueError(
            "Re Zc <= 0: beta times the plane spacing is probably above pi, so the forward and "
            "backward waves were swapped; use planes closer together"
        )

    v_fit = forward * np.exp(-gamma * u[:, None]) + backward * np.exp(gamma * u[:, None])
    i_fit = admittance * shape
    omega = 2 * np.pi * frequencies
    return PortFit(
        frequencies=frequencies,
        gamma=gamma,
        forward=forward,
        backward=backward,
        zc=1 / admittance,
        eps_eff_raw=-((C0 * gamma / omega) ** 2),
        eps_eff_corrected=corrected_eps_eff(gamma, frequencies, dz, dt),
        residual_v=np.linalg.norm(voltage - v_fit, axis=0) / np.linalg.norm(voltage, axis=0),
        residual_i=np.linalg.norm(i - i_fit, axis=0) / np.linalg.norm(i, axis=0),
    )


def s_from_runs(runs):
    """S-parameters, shape (frequencies, ports, ports), from one run per port (design log, D-014).

    runs[j][i] is the PortFit of port i in the run that excites port j. The waves that come back
    from the terminations reach the DUT as well, so in run j every port can have an incident wave.
    With the matrices a[i, j] and b[i, j] of all runs, b = S a gives S = b a^-1, whatever the
    terminations are.
    """
    ports = len(runs)
    if any(len(run) != ports for run in runs):
        raise ValueError("need one run per port, each with a fit of every port")
    frequencies = runs[0][0].frequencies
    if any(not np.array_equal(fit.frequencies, frequencies) for run in runs for fit in run):
        raise ValueError("all fits must have the same frequencies")
    # [run j, port i, frequency] -> [frequency, port i, run j]
    a = np.array([[fit.incident for fit in run] for run in runs]).transpose(2, 1, 0)
    b = np.array([[fit.scattered for fit in run] for run in runs]).transpose(2, 1, 0)
    return b @ np.linalg.inv(a)


def _two_by_two(m11, m12, m21, m22):
    m11, m12, m21, m22 = np.broadcast_arrays(m11, m12, m21, m22)
    return np.stack([np.stack([m11, m12], axis=-1), np.stack([m21, m22], axis=-1)], axis=-2)


def s_to_abcd(s, z):
    """ABCD matrices from S referred to the impedance z at both ports (Pozar, Table 4.2).

    s has the shape (..., 2, 2); z may vary with frequency. Written for pseudo-waves,
    V = sqrt(z) (a + b) and I = (a - b) / sqrt(z), the formulas hold for complex z as well.
    """
    s11, s12, s21, s22 = s[..., 0, 0], s[..., 0, 1], s[..., 1, 0], s[..., 1, 1]
    return _two_by_two(
        ((1 + s11) * (1 - s22) + s12 * s21) / (2 * s21),
        z * ((1 + s11) * (1 + s22) - s12 * s21) / (2 * s21),
        ((1 - s11) * (1 - s22) - s12 * s21) / (2 * s21 * z),
        ((1 - s11) * (1 + s22) + s12 * s21) / (2 * s21),
    )


def abcd_to_s(abcd, z):
    """S referred to the impedance z at both ports, from ABCD matrices (Pozar, Table 4.2)."""
    a, b, c, d = abcd[..., 0, 0], abcd[..., 0, 1], abcd[..., 1, 0], abcd[..., 1, 1]
    denominator = a + b / z + c * z + d
    return _two_by_two(
        (a + b / z - c * z - d) / denominator,
        2 * (a * d - b * c) / denominator,
        2 / denominator,
        (-a + b / z - c * z + d) / denominator,
    )


def renormalize(s, z_from, z_to):
    """S referred to z_to at both ports, from S referred to z_from at both ports."""
    return abcd_to_s(s_to_abcd(s, z_from), z_to)


def line_abcd(gamma, zc, length):
    """ABCD matrices of a uniform line of the given length.

    [[cosh(gamma l), Zc sinh(gamma l)], [sinh(gamma l) / Zc, cosh(gamma l)]]
    """
    gamma_l = np.asarray(gamma) * length
    return _two_by_two(
        np.cosh(gamma_l), zc * np.sinh(gamma_l), np.sinh(gamma_l) / zc, np.cosh(gamma_l)
    )
