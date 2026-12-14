"""Four-port of a coupled pair from its modes (Phase 4), against independent references (T15)."""

import numpy as np
import pytest
from scipy.linalg import expm

from pcbfield.coupled_lines import (
    Mode,
    coupled_line_s,
    crosstalk_steps,
    four_port_from_modes,
    next_plateau,
    pozar_coupler,
    weak_coupling,
)
from pcbfield.fdtd_model import C0
from pcbfield.time_domain import EDGE_SIGMA, step_response

MM = 1e-3
DF = 0.05e9
FREQUENCIES = np.arange(1, 401) * DF  # 0.05 to 20 GHz
LENGTHS = [1 * MM, 10 * MM, 100 * MM]

# Synthetic modes, near those of the L1 pair at s = w, but lossy and dispersive, with a complex Z0
# and gamma_e != gamma_o at every frequency.
_X = FREQUENCIES / 20e9
EVEN = Mode(z0=62.0 + 1.0 * _X - 0.8j * _X, eps_eff=3.05 + 0.06 * _X**2 - 0.02j * _X)
ODD = Mode(z0=41.0 + 0.5 * _X - 0.5j * _X, eps_eff=2.62 + 0.03 * _X**2 - 0.015j * _X)


def mtl_four_port(frequencies, even, odd, length, reference):
    """S of the four ports from the telegrapher's equations of two coupled lines (T15a).

    The pair is a 2-conductor line with the series impedance Z' and shunt admittance Y' per metre,
    symmetric 2 x 2 matrices [[Zs, Zm], [Zm, Zs]] and [[Ys, Ym], [Ym, Ys]]. A mode with V = (1, +-1)
    sees Zs +- Zm = gamma_m Z_m and Ys +- Ym = gamma_m / Z_m (+ even, - odd). Along z,

        d/dz [V; I] = -[[0, Z'], [Y', 0]] [V; I],

    with I toward +z, so the chain matrix from z = 0 to l is expm(-[[0, Z'], [Y', 0]] l). The four
    port voltages and currents into the section are linear in V and I at z = 0, and so are the
    waves a ~ V + R I and b ~ V - R I: S = b a^-1. Nothing here is shared with four_port_from_modes
    or with the ABCD matrices of transmission.
    """
    s = np.empty((len(frequencies), 4, 4), dtype=complex)
    for n, f in enumerate(frequencies):
        omega = 2 * np.pi * f
        z_e, z_o = even.z0[n], odd.z0[n]
        gamma_e = 1j * omega * np.sqrt(even.eps_eff[n]) / C0
        gamma_o = 1j * omega * np.sqrt(odd.eps_eff[n]) / C0
        z_s, z_m = (gamma_e * z_e + gamma_o * z_o) / 2, (gamma_e * z_e - gamma_o * z_o) / 2
        y_s, y_m = (gamma_e / z_e + gamma_o / z_o) / 2, (gamma_e / z_e - gamma_o / z_o) / 2
        series = np.array([[z_s, z_m], [z_m, z_s]])
        shunt = np.array([[y_s, y_m], [y_m, y_s]])
        # The unknowns are V1, V2, R I1, R I2 at z = 0. With the currents scaled by R both blocks
        # are about gamma in size, which keeps expm accurate.
        system = np.block(
            [[np.zeros((2, 2)), series / reference], [reference * shunt, np.zeros((2, 2))]]
        )
        start = np.eye(4)
        end = expm(-system * length)  # rows: V1, V2, R I1, R I2 at z = l
        voltage = np.array([start[0], end[0], start[1], end[1]])  # ports 1, 2, 3, 4
        current_in = np.array([start[2], -end[2], start[3], -end[3]])  # R times, into the section
        s[n] = (voltage - current_in) @ np.linalg.inv(voltage + current_in)
    return s


@pytest.mark.parametrize("length", LENGTHS)
@pytest.mark.parametrize("reference", [30.0, 50.0, 75.0])
def test_four_port_matches_the_coupled_line_equations(length, reference):
    """T15a: the even/odd composition against the chain matrix of the coupled line, 1e-12.

    A swapped port or the sign of Se - So moves NEXT or FEXT by their full size, 1e-2 or more.
    """
    s = coupled_line_s(FREQUENCIES, EVEN, ODD, length, reference)
    reference_s = mtl_four_port(FREQUENCIES, EVEN, ODD, length, reference)
    assert np.max(abs(reference_s[:, 2, 0])) > 1e-2  # NEXT is there
    assert np.max(abs(reference_s[:, 3, 0])) > 1e-3  # and FEXT
    assert np.max(abs(s - reference_s)) <= 1e-12


# An ideal TEM coupler: one eps_eff for both modes, ports in sqrt(Ze Zo).
COUPLER_EVEN = Mode(z0=62.0, eps_eff=2.9)
COUPLER_ODD = Mode(z0=41.0, eps_eff=2.9)


@pytest.mark.parametrize("length", LENGTHS)
def test_ideal_coupler_matches_pozar(length):
    """T15b: with gamma_e = gamma_o the four-port is Pozar's coupler, and its far end is isolated.

    Limits: |S41| 1e-14, S31 and S21 1e-12 off the closed form.
    """
    z_e, z_o = COUPLER_EVEN.z0, COUPLER_ODD.z0
    reference = np.sqrt(z_e * z_o)
    s = coupled_line_s(FREQUENCIES, COUPLER_EVEN, COUPLER_ODD, length, reference)
    theta = 2 * np.pi * FREQUENCIES * np.sqrt(2.9) / C0 * length
    through, coupled = pozar_coupler(theta, (z_e - z_o) / (z_e + z_o))
    assert np.max(abs(coupled)) > 1e-2
    assert np.max(abs(s[:, 3, 0])) <= 1e-14
    assert np.max(abs(s[:, 2, 0] - coupled)) <= 1e-12
    assert np.max(abs(s[:, 1, 0] - through)) <= 1e-12


# Dispersionless modes, those of the time-domain test T16a.
STEADY_EVEN = Mode(z0=62.0, eps_eff=3.05)
STEADY_ODD = Mode(z0=41.0, eps_eff=2.62)


def test_pair_is_two_separate_wires_at_dc():
    """At DC each trace connects its own two ports, and nothing reaches the other trace."""
    s = coupled_line_s([0.0], STEADY_EVEN, STEADY_ODD, 50 * MM, 50.0)[0]
    expected = np.zeros((4, 4))
    expected[0, 1] = expected[1, 0] = expected[2, 3] = expected[3, 2] = 1
    np.testing.assert_array_equal(s, expected)


def test_four_port_is_symmetric_by_construction():
    """Mirror and reciprocity of the composition: S31 = S13, S41 = S14 = S32, S21 = S43."""
    rng = np.random.default_rng(1)
    s_even, s_odd = (rng.normal(size=(3, 2, 2)) + 1j * rng.normal(size=(3, 2, 2)) for _ in "eo")
    s_even, s_odd = s_even + s_even.swapaxes(1, 2), s_odd + s_odd.swapaxes(1, 2)  # reciprocal
    s = four_port_from_modes(s_even, s_odd)
    np.testing.assert_array_equal(s, s.swapaxes(1, 2))
    np.testing.assert_array_equal(s[:, 2:, 2:], s[:, :2, :2])  # the victim sees what the aggressor
    np.testing.assert_array_equal(s[:, 2, 0], (s_even - s_odd)[:, 0, 0] / 2)  # NEXT
    np.testing.assert_array_equal(s[:, 3, 0], (s_even - s_odd)[:, 1, 0] / 2)  # FEXT


@pytest.mark.parametrize("reference", [30.0, 50.0, np.sqrt(62.0 * 41.0)])
def test_next_plateau_matches_the_step_response(reference):
    """NEXT of a step lies on (rho_e - rho_o) / 2 from the end of its edge until the echo, 1e-4.

    Dispersionless modes, 50 mm: the plateau lasts from 4 sigma after the edge's middle to 4 sigma
    before the faster mode's round trip 2 T_o.
    """
    frequencies = np.arange(401) * DF
    s = coupled_line_s(frequencies, STEADY_EVEN, STEADY_ODD, 50 * MM, reference)
    t, near_end = step_response(frequencies, s[:, 2, 0])
    round_trip = 2 * 50 * MM * np.sqrt(STEADY_ODD.eps_eff) / C0
    plateau = (t >= 4 * EDGE_SIGMA) & (t <= round_trip - 4 * EDGE_SIGMA)
    expected = next_plateau(STEADY_EVEN.z0, STEADY_ODD.z0, reference)
    assert abs(expected) > 0.05
    assert np.count_nonzero(plateau) > 100
    assert np.max(abs(near_end[plateau].real - expected)) <= 1e-4


def test_next_plateau_in_sqrt_ze_zo_is_pozars_backward_coupling():
    """At R = sqrt(Ze Zo) the plateau equals C / (1 + sqrt(1 - C^2)), C = (Ze - Zo) / (Ze + Zo)."""
    z_e, z_o = 62.0, 41.0
    coupling = (z_e - z_o) / (z_e + z_o)
    expected = coupling / (1 + np.sqrt(1 - coupling**2))
    assert next_plateau(z_e, z_o, np.sqrt(z_e * z_o)) == pytest.approx(expected, rel=1e-14)


def test_crosstalk_steps_add_the_exact_dc_value():
    """crosstalk_steps from 0.05 GHz equals the step response of S with the DC value written out.

    At DC the pair is two wires (S21 = S43 = 1, the rest 0) whatever its modes. These are
    dispersive, so the values that stand in for DC differ from all others.
    """
    dc = np.zeros((1, 4, 4))
    dc[0, 1, 0] = dc[0, 0, 1] = dc[0, 3, 2] = dc[0, 2, 3] = 1
    s = np.concatenate([dc, coupled_line_s(FREQUENCIES, EVEN, ODD, 10 * MM, 50.0)])
    t_expected, expected = step_response(np.concatenate([[0.0], FREQUENCIES]), s[:, 2:, 0])
    t, near_end, far_end = crosstalk_steps(FREQUENCIES, EVEN, ODD, 10 * MM, 50.0)
    np.testing.assert_array_equal(t, t_expected)
    assert np.max(abs(expected[:, 0])) > 0.05  # NEXT
    assert np.max(abs(expected[:, 1])) > 1e-3  # FEXT
    assert np.max(abs(near_end - expected[:, 0].real)) <= 1e-15
    assert np.max(abs(far_end - expected[:, 1].real)) <= 1e-15
    assert np.max(abs(expected.imag)) <= 1e-12  # a real step has a real response


def test_crosstalk_steps_of_constant_modes_reach_the_next_plateau():
    """Modes given as constants: NEXT lies on (rho_e - rho_o) / 2 until the echo, 1e-4."""
    t, near_end, _ = crosstalk_steps(FREQUENCIES, STEADY_EVEN, STEADY_ODD, 50 * MM, 50.0)
    round_trip = 2 * 50 * MM * np.sqrt(STEADY_ODD.eps_eff) / C0
    plateau = (t >= 4 * EDGE_SIGMA) & (t <= round_trip - 4 * EDGE_SIGMA)
    expected = next_plateau(STEADY_EVEN.z0, STEADY_ODD.z0, 50.0)
    assert np.max(abs(near_end[plateau] - expected)) <= 1e-4


# Inductance and capacitance matrices per metre of a pair, with the coupling of a microstrip:
# Lm / L = 0.2 > Cm / C = 0.125 (the capacitances in Maxwell's form, C12 = -Cm). The matrices are
# chosen so that neither mode has the delay sqrt(L C): (L +- Lm)(C -+ Cm) != L C.
L_MATRIX = np.array([[400e-9, 80e-9], [80e-9, 400e-9]])
C_MATRIX = np.array([[120e-12, -15e-12], [-15e-12, 120e-12]])


def modes_of_matrices(inductance, capacitance):
    """Z0 and eps_eff of the even and odd mode: the matrices seen by V = (1, 1) and (1, -1)."""
    modes = []
    for vector in (np.array([1.0, 1.0]), np.array([1.0, -1.0])):
        l_mode = vector @ inductance @ vector / 2
        c_mode = vector @ capacitance @ vector / 2
        modes.append(Mode(z0=np.sqrt(l_mode / c_mode), eps_eff=C0**2 * l_mode * c_mode))
    return modes


def test_weak_coupling_recovers_the_matrices():
    """Lm / L, Cm / C and sqrt(L C) from the modes equal those of the matrices, to rounding."""
    even, odd = modes_of_matrices(L_MATRIX, C_MATRIX)
    inductive, capacitive, delay = weak_coupling(even, odd)
    assert inductive == pytest.approx(0.2, rel=1e-13)
    assert capacitive == pytest.approx(0.125, rel=1e-13)
    assert delay == pytest.approx(np.sqrt(400e-9 * 120e-12), rel=1e-13)


def test_weak_coupling_in_one_dielectric_is_pozars_coupling():
    """With eps_e = eps_o both ratios are C = (Ze - Zo) / (Ze + Zo), so the far end gets nothing.

    Then L C = eps / c^2 + Lm Cm (the product of the matrices is eps / c^2 times the identity), so
    sqrt(L C) = sqrt(eps) / (c sqrt(1 - C^2)).
    """
    inductive, capacitive, delay = weak_coupling(COUPLER_EVEN, COUPLER_ODD)
    coupling = (COUPLER_EVEN.z0 - COUPLER_ODD.z0) / (COUPLER_EVEN.z0 + COUPLER_ODD.z0)
    assert inductive == pytest.approx(coupling, rel=1e-14)
    assert capacitive == pytest.approx(coupling, rel=1e-14)
    assert delay == pytest.approx(np.sqrt(2.9) / C0 / np.sqrt(1 - coupling**2), rel=1e-14)
