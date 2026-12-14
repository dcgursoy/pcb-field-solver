"""Crosstalk of a symmetric pair of lines, from its even and odd mode (Phase 4, design log D-030).

A uniform coupled section of length l has four ports, each terminated in the same resistor R:

    port 1: aggressor, near end        port 2: aggressor, far end
    port 3: victim, near end           port 4: victim, far end

so NEXT is S31 and FEXT is S41. The reference planes are the end faces of the section.

The pair, its terminations and the four ports are symmetric about the plane between the traces, so
the even and the odd mode never mix. Each mode is a two-port, the line of one trace with that mode's
Z0 and eps_eff, terminated in R: a port of a half model measures V and I of one trace, and the
resistor at each trace gives V = -R I in both modes. With the even and odd waves
a_e = (a1 + a3) / 2 and a_o = (a1 - a3) / 2, and the ports in the order 1, 2, 3, 4,

    S = 1/2 [[Se + So, Se - So], [Se - So, Se + So]],

with Se and So the 2 x 2 S of the modes (four_port_from_modes). The composition is exact for a
uniform symmetric pair. Each mode's S at any length follows from its Z0(f) and eps_eff(f)
(line_cases.line_s_parameters), so one run per mode gives the four-port at every length.
"""

from dataclasses import dataclass

import numpy as np

from pcbfield.fdtd_model import C0
from pcbfield.line_cases import line_s_parameters
from pcbfield.time_domain import step_response


@dataclass(frozen=True)
class Mode:
    """Z0 of one trace and eps_eff in one mode of the pair, per frequency or constant.

    Complex values describe a lossy mode: eps_eff = eps' - j eps'' with eps'' > 0.
    """

    z0: np.ndarray  # ohm
    eps_eff: np.ndarray


def four_port_from_modes(s_even, s_odd):
    """S of the four ports 1 to 4 from the 2 x 2 S of the even and the odd mode (D-030).

    s_even and s_odd have the shape (..., 2, 2), index 0 the near end and 1 the far end, both
    referred to the resistor of the ports. The result has the shape (..., 4, 4).
    """
    s_even = np.asarray(s_even)
    s_odd = np.asarray(s_odd)
    same_trace = (s_even + s_odd) / 2  # from ports 1, 2 to ports 1, 2, and 3, 4 to 3, 4
    other_trace = (s_even - s_odd) / 2  # from ports 1, 2 to ports 3, 4, and back
    return np.block([[same_trace, other_trace], [other_trace, same_trace]])


def coupled_line_s(frequencies, even, odd, length, reference):
    """S of the four ports of `length` of a coupled pair, each port terminated in `reference`.

    even and odd are the pair's Modes. At DC the pair is two separate wires: S21 = S43 = 1 and every
    other entry 0.
    """
    s_even = line_s_parameters(frequencies, even.z0, even.eps_eff, length, reference)
    s_odd = line_s_parameters(frequencies, odd.z0, odd.eps_eff, length, reference)
    return four_port_from_modes(s_even, s_odd)


def pozar_coupler(theta, coupling):
    """S21 and S31 of an ideal coupled-line coupler (Pozar, Microwave Engineering, 4th ed., 7.6).

    Both modes have the same electrical length theta = beta l; the ports are terminated in
    sqrt(Ze Zo), and coupling = (Ze - Zo) / (Ze + Zo). Such a coupler is matched (S11 = 0) and its
    far end is isolated (S41 = 0). Returns (S21, S31):

        S21 = sqrt(1 - C^2) / (sqrt(1 - C^2) cos theta + j sin theta),
        S31 = j C sin theta / (sqrt(1 - C^2) cos theta + j sin theta).
    """
    theta = np.asarray(theta)
    through = np.sqrt(1 - coupling**2)
    denominator = through * np.cos(theta) + 1j * np.sin(theta)
    return through / denominator, 1j * coupling * np.sin(theta) / denominator


def next_plateau(z_even, z_odd, reference):
    """NEXT of a step, after its edge and before the far end answers: (rho_e - rho_o) / 2.

    rho_m = (Z_m - R) / (Z_m + R) is the reflection of each mode at the near end, the whole response
    until the step has gone to the far end and back. Exact for Z0 that do not change with frequency.
    """
    rho_even = (z_even - reference) / (z_even + reference)
    rho_odd = (z_odd - reference) / (z_odd + reference)
    return (rho_even - rho_odd) / 2


def crosstalk_steps(frequencies, even, odd, length, reference):
    """NEXT and FEXT of a unit step into port 1: the victim's near and far end in time (D-029).

    frequencies are df, 2 df, ... without DC, and the Modes are given there (or are constant). At DC
    the pair is two separate wires whatever its Z0 and eps_eff, so S there is exact; the Modes'
    values at the first frequency stand in for DC. With all ports in R, the voltage at port k over
    the incident step of the source is the step response of Sk1. Returns (t, next, fext), with t
    the time after the middle of the edge (time_domain.step_response).
    """
    frequencies = np.asarray(frequencies, dtype=float)
    with_dc = np.concatenate([[0.0], frequencies])

    def from_dc(values):
        values = np.broadcast_to(values, frequencies.shape)
        return np.concatenate([values[:1], values])

    even = Mode(from_dc(even.z0), from_dc(even.eps_eff))
    odd = Mode(from_dc(odd.z0), from_dc(odd.eps_eff))
    s = coupled_line_s(with_dc, even, odd, length, reference)
    t, response = step_response(with_dc, s[:, 2:, 0])  # S31 and S41
    return t, response[:, 0].real, response[:, 1].real


def weak_coupling(even, odd):
    """Lm / L, Cm / C and sqrt(L C) of a pair, from Z0 and eps_eff of its two modes.

    Per length the pair has the inductances [[L, Lm], [Lm, L]] and the capacitances
    [[C, -Cm], [-Cm, C]], Cm > 0. The even mode sees L + Lm and C - Cm, the odd mode L - Lm and
    C + Cm. A mode with Z_m = sqrt(L_m / C_m) and sqrt(eps_m) / c = sqrt(L_m C_m) has
    L_m = Z_m sqrt(eps_m) / c and C_m = sqrt(eps_m) / (c Z_m). sqrt(L C) is the delay per length of
    one trace with the coupling terms left out.

    The ratios give the textbook weak-coupling crosstalk of a matched line:
    NEXT (Lm / L + Cm / C) / 4, and FEXT (Cm / C - Lm / L) / 2 times delay times the edge's slope.
    """
    l_even, l_odd = (m.z0 * np.sqrt(m.eps_eff) / C0 for m in (even, odd))
    c_even, c_odd = (np.sqrt(m.eps_eff) / (C0 * m.z0) for m in (even, odd))
    inductance, mutual_inductance = (l_even + l_odd) / 2, (l_even - l_odd) / 2
    capacitance, mutual_capacitance = (c_even + c_odd) / 2, (c_odd - c_even) / 2
    return (
        mutual_inductance / inductance,
        mutual_capacitance / capacitance,
        np.sqrt(inductance * capacitance),
    )
