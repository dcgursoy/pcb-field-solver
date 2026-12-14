"""Line fit and S-parameters of the ports (Phase 3), on waves of the discrete line of the grid."""

import numpy as np
import pytest

from pcbfield.fdtd_model import C0
from pcbfield.fdtd_theory import discrete_line, lossy_permittivity, yee_line_wavenumber
from pcbfield.signals import probe_offset, spectrum
from pcbfield.transmission import (
    MAX_BETA_SPACING,
    MIN_BETA_SPACING,
    RESIDUAL_LIMIT,
    abcd_to_s,
    fit_port,
    line_abcd,
    plane_spacing,
    renormalize,
    s_from_runs,
    s_to_abcd,
    split_waves,
)

MM = 1e-3
DZ = 0.1 * MM
# Just below 0.99 of the limit for 20 um cells across the line, so that 1 ns is 21650 steps and the
# test records below are periodic at the frequencies F_T3.
STEPS_PER_NS = 21650
DT = 1e-9 / STEPS_PER_NS
F = np.arange(4, 81) * 0.25e9  # 1 to 20 GHz
EPS = 4.2
SIGMA = 0.0467  # S/m, the lossy stripline of the Phase 3 validation
Z_AIR = 50 * np.sqrt(EPS)  # impedance of the line with air instead of the dielectric
CELLS = 100  # of the port lines below; planes every 25 cells, 2.5 mm
PLANES = np.arange(0, CELLS + 1, 25)


def test_time_step_is_stable():
    assert DT < 0.99 / (C0 * np.sqrt(2 / (0.02 * MM) ** 2 + 1 / DZ**2))


def line_records(frequencies, eps, forward, backward, *, reference_z, direction, z_air=Z_AIR):
    """V at the nodes k dz and I toward +z at (k + 1/2) dz of the discrete line, k = 0..CELLS.

    The two waves give V and I at the start, k = 0. From there the difference equations of the
    line, not the formula of the waves, give the rest:

        V_(k+1) = V_k - j omega~ L dz I_(k+1/2),   I_(k+3/2) = I_(k+1/2) - j omega~ C dz V_(k+1),

    with L = z_air / c and C = eps / (z_air c). So the planes further on test that the waves have
    the form fit_port assumes, with gamma from yee_line_wavenumber and Zc = z_air / sqrt(eps).
    """
    gamma = 1j * yee_line_wavenumber(frequencies, eps, DZ, DT)
    zc = z_air / np.sqrt(eps)
    u_v = direction * (0 - reference_z)
    u_i = direction * (DZ / 2 - reference_z)
    v = [forward * np.exp(-gamma * u_v) + backward * np.exp(gamma * u_v)]
    i = [direction * (forward * np.exp(-gamma * u_i) - backward * np.exp(gamma * u_i)) / zc]
    omega_tilde = 2 / DT * np.sin(np.pi * np.asarray(frequencies) * DT)
    inductance, capacitance = z_air / C0, eps / (z_air * C0)
    for _ in range(CELLS):
        v.append(v[-1] - 1j * omega_tilde * inductance * DZ * i[-1])
        i.append(i[-1] - 1j * omega_tilde * capacitance * DZ * v[-1])
    return np.array(v), np.array(i)


def fit_planes(
    frequencies,
    v,
    i,
    *,
    reference_z,
    direction,
    planes=PLANES,
    min_beta_spacing=MIN_BETA_SPACING,
):
    return fit_port(
        frequencies,
        v[planes],
        planes * DZ,
        i[planes],
        planes * DZ + DZ / 2,
        reference_z=reference_z,
        direction=direction,
        dz=DZ,
        dt=DT,
        min_beta_spacing=min_beta_spacing,
    )


# The DUT is 1 mm beyond the last plane (direction +1) or 1 mm before the first (direction -1).
REFERENCE = {1: CELLS * DZ + 1 * MM, -1: -1 * MM}


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("conductivity", [0.0, SIGMA])
def test_fit_recovers_the_waves_of_the_discrete_line(direction, conductivity):
    eps = lossy_permittivity(EPS, conductivity, F, DT)
    forward = np.exp(1j * F / 3e9)
    backward = 0.3 * np.exp(-1j * F / 7e9)
    v, i = line_records(
        F, eps, forward, backward, reference_z=REFERENCE[direction], direction=direction
    )
    fit = fit_planes(F, v, i, reference_z=REFERENCE[direction], direction=direction)

    gamma = 1j * yee_line_wavenumber(F, eps, DZ, DT)
    np.testing.assert_allclose(fit.gamma, gamma, rtol=1e-10)
    np.testing.assert_allclose(fit.zc, Z_AIR / np.sqrt(eps), rtol=1e-10)
    np.testing.assert_allclose(fit.forward, forward, rtol=1e-10)
    np.testing.assert_allclose(fit.backward, backward, rtol=1e-10)
    np.testing.assert_allclose(fit.reflection, backward / forward, rtol=1e-10)
    np.testing.assert_allclose(fit.eps_eff_corrected, eps, rtol=1e-10)
    raw = -((C0 * gamma / (2 * np.pi * F)) ** 2)
    np.testing.assert_allclose(fit.eps_eff_raw, raw, rtol=1e-10)
    assert abs(fit.eps_eff_raw[-1] / EPS - 1) > 1e-4  # the correction is not idle
    assert np.all(fit.residual_v < 1e-12) and np.all(fit.residual_i < 1e-12)
    assert np.all(fit.valid)
    if conductivity:
        assert np.all(fit.gamma.real > 1e-3 * fit.gamma.imag)  # the loss is really there
        assert np.all(abs(fit.zc.imag) > 1e-5 * fit.zc.real)


def test_fit_with_noise_has_the_expected_error():
    """Relative noise e on V and I. gamma follows from cosh(gamma spacing), whose slope is
    spacing sin(beta spacing), so beta has a relative error of about e / (beta spacing)^2 when
    beta spacing is small. The other results inherit it.
    """
    rng = np.random.default_rng(1)
    noise = 1e-6
    forward, backward = np.ones(len(F)), 0.3 * np.ones(len(F))
    v, i = line_records(F, EPS, forward, backward, reference_z=REFERENCE[1], direction=1)
    v = v + noise * (rng.standard_normal(v.shape) + 1j * rng.standard_normal(v.shape))
    i = i + noise / 50 * (rng.standard_normal(i.shape) + 1j * rng.standard_normal(i.shape))
    fit = fit_planes(F, v, i, reference_z=REFERENCE[1], direction=1)

    beta_spacing = yee_line_wavenumber(F, EPS, DZ, DT) * PLANES[1] * DZ
    bound = 10 * noise / (beta_spacing * np.sin(beta_spacing))
    assert np.all(abs(fit.eps_eff_corrected / EPS - 1) < 2 * bound)
    assert np.all(abs(fit.zc / 50 - 1) < bound)
    assert np.all(abs(fit.forward - forward) < bound)
    assert np.all(abs(fit.backward - backward) < bound)
    # The residual of V shows the noise. That of I also shows the error of gamma, which the fit of
    # I takes from V.
    assert np.all(fit.residual_v < 10 * noise) and np.all(fit.residual_i < bound)
    assert np.all(fit.residual_v > noise / 10) and np.all(fit.residual_i > noise / 10)
    assert np.all(fit.valid)


def test_a_second_wave_makes_the_fit_invalid():
    """1 % of a second mode with 1.3 times beta cannot be fitted by one pair of waves at 20 GHz."""
    v, i = line_records(F, EPS, 1.0, 0.0, reference_z=REFERENCE[1], direction=1)
    other_v, other_i = line_records(F, 1.69 * EPS, 0.01, 0.0, reference_z=REFERENCE[1], direction=1)
    fit = fit_planes(F, v + other_v, i + other_i, reference_z=REFERENCE[1], direction=1)
    assert not fit.valid[-1]
    np.testing.assert_array_equal(
        fit.valid, np.maximum(fit.residual_v, fit.residual_i) <= RESIDUAL_LIMIT
    )
    # The residuals are relative to the data, not to the fit. For V their norms differ by 4e-6 at
    # 20 GHz.
    u = PLANES[:, None] * DZ - REFERENCE[1]
    v_fit = fit.forward * np.exp(-fit.gamma * u) + fit.backward * np.exp(fit.gamma * u)
    u_i = u + DZ / 2
    i_fit = (
        fit.forward * np.exp(-fit.gamma * u_i) - fit.backward * np.exp(fit.gamma * u_i)
    ) / fit.zc
    for residual, data, model in [
        (fit.residual_v, (v + other_v)[PLANES], v_fit),
        (fit.residual_i, (i + other_i)[PLANES], i_fit),
    ]:
        relative = np.linalg.norm(data - model, axis=0) / np.linalg.norm(data, axis=0)
        np.testing.assert_allclose(residual, relative, rtol=1e-9)
    alone = fit_planes(F, v, i, reference_z=REFERENCE[1], direction=1)
    assert np.all(alone.valid)


def test_a_second_wave_can_hide_at_low_frequency():
    """The limit of the residual check: at 1 GHz the planes span only 0.43 rad, and the same second
    mode is fitted away with a small residual, while it moves Zc by more than 1e-3.
    """
    v, i = line_records(F, EPS, 1.0, 0.0, reference_z=REFERENCE[1], direction=1)
    other_v, other_i = line_records(F, 1.69 * EPS, 0.01, 0.0, reference_z=REFERENCE[1], direction=1)
    fit = fit_planes(F, v + other_v, i + other_i, reference_z=REFERENCE[1], direction=1)
    assert max(fit.residual_v[0], fit.residual_i[0]) < 1e-4
    assert abs(fit.zc[0] / 50 - 1) > 1e-3


def test_plane_spacing_for_the_phase_3_band():
    """eps_eff at most 4.2 over 1 to 20 GHz with dz = 0.1 mm: 29 steps, 2.9 mm."""
    beta = yee_line_wavenumber(np.array([1e9, 20e9]), EPS, DZ, DT)
    assert plane_spacing(beta[0], beta[1], DZ) == pytest.approx(2.9 * MM, rel=1e-12)


@pytest.mark.parametrize("eps", [1.0, 2.2, 4.2, 10.2])
def test_plane_spacing_is_the_largest_allowed_multiple_of_dz(eps):
    beta = yee_line_wavenumber(np.array([2e9, 20e9]), eps, DZ, DT)
    spacing = plane_spacing(beta[0], beta[1], DZ)
    steps = spacing / DZ
    assert steps == pytest.approx(round(steps), abs=1e-9)
    assert beta[1] * spacing <= MAX_BETA_SPACING < beta[1] * (spacing + DZ)
    assert beta[0] * spacing >= MIN_BETA_SPACING


def test_plane_spacing_refuses_a_band_that_is_too_wide():
    beta = yee_line_wavenumber(np.array([0.5e9, 20e9]), EPS, DZ, DT)
    assert beta[0] * 2.9 * MM < MIN_BETA_SPACING
    with pytest.raises(ValueError, match="no plane spacing"):
        plane_spacing(beta[0], beta[1], DZ)
    with pytest.raises(ValueError, match="no plane spacing"):
        plane_spacing(beta[0], 1e5, DZ)  # not even one step


def test_a_lower_bound_lets_one_set_of_planes_reach_a_quarter_gigahertz():
    """The band of the via runs, 0.25 to 20 GHz, with the lower bound 0.02 (design log, D-029).

    The spacing is that of 1 to 20 GHz, 2.9 mm, where beta times the spacing is 0.031 at 0.25 GHz.
    The default bound refuses it.
    """
    beta = yee_line_wavenumber(np.array([0.25e9, 20e9]), EPS, DZ, DT)
    with pytest.raises(ValueError, match="between 0.1 and"):
        plane_spacing(beta[0], beta[1], DZ)
    spacing = plane_spacing(beta[0], beta[1], DZ, min_beta_spacing=0.02)
    assert spacing == pytest.approx(2.9 * MM, rel=1e-12)
    assert 0.02 < beta[0] * spacing < MIN_BETA_SPACING
    with pytest.raises(ValueError, match="between 0.04 and"):
        plane_spacing(beta[0], beta[1], DZ, min_beta_spacing=0.04)


def test_fit_with_a_lower_bound_accepts_close_planes_and_stays_exact():
    """Planes 1 mm apart at 1 GHz, beta spacing 0.043: refused by default, exact with 0.02."""
    frequencies = np.array([1e9, 10e9])
    planes = np.arange(0, 101, 10)
    v, i = line_records(frequencies, EPS, 1.0, 0.2, reference_z=REFERENCE[1], direction=1)
    kwargs = {"reference_z": REFERENCE[1], "direction": 1, "planes": planes}
    with pytest.raises(ValueError, match="outside 0.1 to"):
        fit_planes(frequencies, v, i, **kwargs)
    fit = fit_planes(frequencies, v, i, **kwargs, min_beta_spacing=0.02)
    gamma = 1j * yee_line_wavenumber(frequencies, EPS, DZ, DT)
    assert 0.02 < gamma.imag[0] * 10 * DZ < MIN_BETA_SPACING
    np.testing.assert_allclose(fit.gamma, gamma, rtol=1e-9)
    np.testing.assert_allclose(fit.zc, Z_AIR / np.sqrt(EPS), rtol=1e-9)
    np.testing.assert_allclose(fit.reflection, 0.2, rtol=1e-9)
    with pytest.raises(ValueError, match="outside 0.05 to"):
        fit_planes(frequencies, v, i, **kwargs, min_beta_spacing=0.05)


@pytest.mark.parametrize(
    ("frequency", "planes"),
    [
        (1e9, np.arange(0, 101, 10)),  # 1 mm apart at 1 GHz: beta spacing 0.043
        (25e9, PLANES),  # 2.5 mm apart at 25 GHz: beta spacing 2.69
    ],
)
def test_fit_refuses_planes_too_close_or_too_far_apart(frequency, planes):
    frequencies = np.array([10e9, frequency])
    v, i = line_records(frequencies, EPS, 1.0, 0.2, reference_z=REFERENCE[1], direction=1)
    with pytest.raises(ValueError, match="beta times the plane spacing"):
        fit_planes(frequencies, v, i, reference_z=REFERENCE[1], direction=1, planes=planes)


@pytest.mark.parametrize("conductivity", [0.0, SIGMA])
def test_fit_sees_planes_more_than_pi_apart(conductivity):
    """At 40 GHz the 2.5 mm planes are 4.3 rad apart in beta. The recurrence can only return up to
    pi and folds this back to 2 pi - 4.3, inside the allowed range, with the waves swapped. Re Zc
    then comes out negative, from a matched line to a full reflection, and the fit raises.
    """
    frequencies = np.array([40e9])
    eps = lossy_permittivity(EPS, conductivity, frequencies, DT)
    beta_spacing = yee_line_wavenumber(frequencies, eps, DZ, DT).real[0] * PLANES[1] * DZ
    assert beta_spacing == pytest.approx(4.30, abs=0.005)
    assert MIN_BETA_SPACING < 2 * np.pi - beta_spacing < MAX_BETA_SPACING
    for reflection in [0.0, 1e-3, 1e-3j, 0.1j, -0.3, 1.0, 1j]:
        v, i = line_records(
            frequencies, eps, 1.0, reflection, reference_z=REFERENCE[1], direction=1
        )
        with pytest.raises(ValueError, match="Re Zc"):
            fit_planes(frequencies, v, i, reference_z=REFERENCE[1], direction=1)


def test_upper_guard_uses_beta_not_the_loss():
    """The waves are confused at beta spacing = pi, whatever the loss. A line with alpha = 2/3 beta
    and planes 2 mm apart has beta spacing below 0.8 pi but |gamma| spacing above it: the fit must
    accept it.
    """
    frequencies = np.array([20e9])
    eps = lossy_permittivity(EPS, 11.0, frequencies, DT)
    planes = np.arange(0, CELLS + 1, 20)
    gamma = 1j * yee_line_wavenumber(frequencies, eps, DZ, DT)
    assert gamma.imag[0] * 20 * DZ < MAX_BETA_SPACING < abs(gamma[0]) * 20 * DZ
    assert gamma.real[0] > 0.5 * gamma.imag[0]
    v, i = line_records(frequencies, eps, 1.0, 0.2, reference_z=REFERENCE[1], direction=1)
    fit = fit_planes(frequencies, v, i, reference_z=REFERENCE[1], direction=1, planes=planes)
    np.testing.assert_allclose(fit.gamma, gamma, rtol=1e-10)
    assert fit.valid[0]


def test_fit_refuses_bad_planes_and_direction():
    v, i = line_records(F, EPS, 1.0, 0.2, reference_z=REFERENCE[1], direction=1)
    with pytest.raises(ValueError, match="equally spaced"):
        fit_planes(F, v, i, reference_z=0, direction=1, planes=np.array([0, 25, 50, 76, 100]))
    with pytest.raises(ValueError, match="equally spaced"):
        fit_planes(F, v, i, reference_z=0, direction=1, planes=PLANES[::-1])
    with pytest.raises(ValueError, match="four planes"):
        fit_planes(F, v, i, reference_z=0, direction=1, planes=PLANES[:3])
    with pytest.raises(ValueError, match="direction"):
        fit_planes(F, v, i, reference_z=0, direction=0)


def random_s(rng, frequencies):
    """Any two-port, not reciprocal, |S_ij| up to 0.7."""
    shape = (len(frequencies), 2, 2)
    return 0.5 * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))


def two_runs(s, z_airs, eps, terminations):
    """PortFits of port 1 (DUT at larger z) and port 2 (DUT at smaller z) for runs 1 and 2.

    The lines of the two ports have the impedances z_airs (with air) and the same eps.

    Run j sends a wave of 1 toward the DUT from port j. The terminations reflect what leaves the
    DUT back to it, so a = e_j + G b, b = S a, a = (1 - G S)^-1 e_j, with G = diag(terminations).
    """
    g = np.zeros_like(s)
    g[:, 0, 0], g[:, 1, 1] = terminations
    a_all = np.linalg.inv(np.eye(2) - g @ s)  # [frequency, port, run]
    b_all = s @ a_all
    runs = []
    for run in range(2):
        fits = []
        for port, direction in enumerate((1, -1)):
            zc = z_airs[port] / np.sqrt(eps)
            forward = np.sqrt(zc) * a_all[:, port, run]
            backward = np.sqrt(zc) * b_all[:, port, run]
            reference = REFERENCE[direction]
            v, i = line_records(
                F,
                eps,
                forward,
                backward,
                reference_z=reference,
                direction=direction,
                z_air=z_airs[port],
            )
            fits.append(fit_planes(F, v, i, reference_z=reference, direction=direction))
        runs.append(fits)
    return runs, a_all, b_all


@pytest.mark.parametrize("terminations", [(0.0, 0.0), (0.4j, -0.3 + 0.2j)])
def test_s_from_two_runs_does_not_depend_on_the_terminations(terminations):
    rng = np.random.default_rng(2)
    s = random_s(rng, F)
    eps = lossy_permittivity(EPS, SIGMA, F, DT)
    runs, a_all, b_all = two_runs(s, (1.2 * Z_AIR, 1.2 * Z_AIR), eps, terminations)
    np.testing.assert_allclose(s_from_runs(runs), s, rtol=0, atol=1e-10)
    if terminations != (0.0, 0.0):
        # b_i / a_j of a single run would be wrong here: the test needs the whole matrix.
        naive = b_all / np.diagonal(a_all, axis1=1, axis2=2)[:, None, :]
        assert np.max(abs(naive - s)) > 1e-2


def test_reciprocal_dut_between_ports_of_different_zc():
    """A reciprocal DUT, V = Z I with a symmetric Z, between a lossless port and a lossy one of 1.5
    times the impedance, so that the two Zc differ in magnitude and in phase. The DUT is given by
    V and I at its ports, not by an S, so the test does not assume how the waves are scaled.

    With the pseudo-waves a = A / sqrt(Zc), S = (Zn + 1)^-1 (Zn - 1) with the symmetric
    Zn = Zc^-1/2 Z Zc^-1/2, so S12 = S21. Scaling by 1 / sqrt(|Zc|) or 1 / sqrt(Re Zc) instead
    multiplies S12 and S21 by different phases, because the phases of the two Zc differ.
    """
    z = np.array([[30 + 20j, 15 - 5j], [15 - 5j, 60 + 10j]])  # ohm, at the reference planes
    currents = np.array([[1.0, 0.2j], [0.3, 1.0]])  # into the DUT, [port, run]
    voltages = z @ currents
    eps = (EPS, lossy_permittivity(EPS, SIGMA, F, DT))
    z_airs = (Z_AIR, 1.5 * Z_AIR)
    runs = [[None, None], [None, None]]
    for port, direction in enumerate((1, -1)):
        zc = z_airs[port] / np.sqrt(eps[port])
        reference = REFERENCE[direction]
        for run in range(2):
            # V = A + B and I = (A - B) / Zc at the reference plane.
            forward = (voltages[port, run] + zc * currents[port, run]) / 2
            backward = (voltages[port, run] - zc * currents[port, run]) / 2
            v, i = line_records(
                F,
                eps[port],
                forward,
                backward,
                reference_z=reference,
                direction=direction,
                z_air=z_airs[port],
            )
            runs[run][port] = fit_planes(F, v, i, reference_z=reference, direction=direction)
    measured = s_from_runs(runs)

    np.testing.assert_allclose(measured[:, 0, 1], measured[:, 1, 0], rtol=1e-10)
    root = np.array([np.diag(np.sqrt([runs[0][0].zc[n], runs[0][1].zc[n]])) for n in range(len(F))])
    zn = np.linalg.inv(root) @ z @ np.linalg.inv(root)
    expected = np.linalg.inv(zn + np.eye(2)) @ (zn - np.eye(2))
    np.testing.assert_allclose(measured, expected, rtol=0, atol=1e-10)
    # The case is not trivial: the two Zc differ in phase, by 5e-3 rad even at 20 GHz.
    phase = abs(np.angle(runs[0][1].zc) - np.angle(runs[0][0].zc))
    assert np.all(phase >= phase[-1]) and phase[-1] == pytest.approx(5.0e-3, abs=5e-5)


def test_s_from_runs_checks_its_input():
    rng = np.random.default_rng(3)
    s = random_s(rng, F)
    runs, *_ = two_runs(s, (Z_AIR, Z_AIR), EPS, (0.1, 0.1))
    with pytest.raises(ValueError, match="one run per port"):
        s_from_runs([runs[0]])
    v, i = line_records(F[:-1], EPS, 1.0, 0.0, reference_z=0, direction=1)
    shorter = fit_planes(F[:-1], v, i, reference_z=0, direction=1)
    with pytest.raises(ValueError, match="same frequencies"):
        s_from_runs([[runs[0][0], runs[0][1]], [runs[1][0], shorter]])


# A complex reference impedance, as a lossy line has.
Z_REF = 48.0 - 1.5j


def test_abcd_and_s_round_trip():
    rng = np.random.default_rng(4)
    s = random_s(rng, F)
    z = Z_REF * (1 + F / 1e11)  # may vary with frequency
    np.testing.assert_allclose(abcd_to_s(s_to_abcd(s, z), z), s, rtol=1e-12, atol=1e-14)
    abcd = s_to_abcd(s, z)
    np.testing.assert_allclose(s_to_abcd(abcd_to_s(abcd, 75.0), 75.0), abcd, rtol=1e-11)


def test_series_impedance_and_shunt_admittance():
    """The textbook two-ports: S11 = Zs / (Zs + 2 Z), S21 = 2 Z / (Zs + 2 Z) for an impedance Zs in
    series, S11 = -Y Z / (2 + Y Z), S21 = 2 / (2 + Y Z) for an admittance Y across the line.
    """
    zs, y = 20.0 + 35j, 0.004 - 0.011j
    series = abcd_to_s(np.array([[1, zs], [0, 1]]), Z_REF)
    np.testing.assert_allclose(
        series, np.array([[zs, 2 * Z_REF], [2 * Z_REF, zs]]) / (zs + 2 * Z_REF), rtol=1e-14
    )
    shunt = abcd_to_s(np.array([[1, 0], [y, 1]]), Z_REF)
    np.testing.assert_allclose(
        shunt, np.array([[-y * Z_REF, 2], [2, -y * Z_REF]]) / (2 + y * Z_REF), rtol=1e-14
    )


def test_line_abcd():
    """A line matched to its own Zc lets the wave through with exp(-gamma l) and reflects nothing.
    Two pieces in a row are one piece of the summed length.
    """
    eps = lossy_permittivity(EPS, SIGMA, F, DT)
    gamma = 1j * yee_line_wavenumber(F, eps, DZ, DT)
    zc = Z_AIR / np.sqrt(eps)
    s = abcd_to_s(line_abcd(gamma, zc, 10 * MM), zc)
    np.testing.assert_allclose(s[:, 0, 0], 0, atol=1e-14)
    np.testing.assert_allclose(s[:, 1, 1], 0, atol=1e-14)
    np.testing.assert_allclose(s[:, 1, 0], np.exp(-gamma * 10 * MM), rtol=1e-13)
    np.testing.assert_allclose(s[:, 0, 1], np.exp(-gamma * 10 * MM), rtol=1e-13)
    joined = line_abcd(gamma, zc, 3 * MM) @ line_abcd(gamma, zc, 7 * MM)
    np.testing.assert_allclose(joined, line_abcd(gamma, zc, 10 * MM), rtol=1e-12)


def test_renormalizing_a_mismatched_line():
    """A line of impedance Z between ports of R: with G = (Z - R) / (Z + R) and t = exp(-gamma l),

    S11 = G (1 - t^2) / (1 - G^2 t^2),   S21 = (1 - G^2) t / (1 - G^2 t^2)   (Pozar).
    """
    eps = lossy_permittivity(EPS, SIGMA, F, DT)
    gamma = 1j * yee_line_wavenumber(F, eps, DZ, DT)
    z = 60 * np.sqrt(EPS) / np.sqrt(eps)
    t = np.exp(-gamma * 10 * MM)
    matched = np.zeros((len(F), 2, 2), dtype=complex)
    matched[:, 0, 1] = matched[:, 1, 0] = t

    s = renormalize(matched, z, 50.0)
    g = (z - 50) / (z + 50)
    np.testing.assert_allclose(s[:, 0, 0], g * (1 - t**2) / (1 - g**2 * t**2), rtol=1e-12)
    np.testing.assert_allclose(s[:, 1, 1], s[:, 0, 0], rtol=1e-12)
    np.testing.assert_allclose(s[:, 1, 0], (1 - g**2) * t / (1 - g**2 * t**2), rtol=1e-12)
    np.testing.assert_allclose(s[:, 0, 1], s[:, 1, 0], rtol=1e-12)
    np.testing.assert_allclose(renormalize(s, 50.0, z), matched, atol=1e-13)


# ---- the whole S machinery on the exact chain of a line with a section (discrete_line) ----------
#
# A homogeneous line, eps_r 4.2, of 340 planes: port 1 planes 0 to 100, port 2 planes 220 to 320,
# and between them the planes 110 and 210 that bound the DUT, 10 mm apart.

CHAIN_PLANES = 340
DUT_START, DUT_END = 110, 210
PORT_2_PLANES = PLANES + 220
C_AIR = 1 / (C0 * Z_AIR)


def chain_eps(eps_line, eps_dut):
    """eps_nodes of the chain: eps_dut between DUT_START and DUT_END, the mean of both on them."""
    k = np.arange(CHAIN_PLANES)[:, None]
    eps = np.where((k > DUT_START) & (k < DUT_END), eps_dut, eps_line) * np.ones(len(F))
    eps[[DUT_START, DUT_END]] = (eps_line + eps_dut) / 2
    return eps


def chain_s(eps_nodes):
    """S from two runs of the chain, each fitted at both ports with fit_port.

    Run 1 is discrete_line as it is: the wave comes from plane 0. Run 2 sends it from the other
    end, as discrete_line says: reversed eps_nodes, reversed rows, the sign of the current changed.
    Row k of that current then lies at k - 1/2, so the current at k + 1/2 is row k + 1.
    """
    v, i = discrete_line(eps_nodes, C_AIR, DZ, DT, F)
    v_back, i_back = discrete_line(eps_nodes[::-1], C_AIR, DZ, DT, F)
    v_back, i_back = v_back[::-1], -i_back[::-1]
    runs = []
    for run_v, run_i in [(v, i), (v_back, i_back[1:])]:
        runs.append(
            [
                fit_planes(F, run_v, run_i, reference_z=DUT_START * DZ, direction=1),
                fit_planes(
                    F, run_v, run_i, reference_z=DUT_END * DZ, direction=-1, planes=PORT_2_PLANES
                ),
            ]
        )
    return s_from_runs(runs), runs


@pytest.mark.parametrize("conductivity", [0.0, SIGMA])
def test_uniform_chain_is_a_matched_line(conductivity):
    """Without a DUT: S11 = S22 = 0 and S21 = S12 = exp(-gamma l), l = 10 mm, with the grid's gamma.

    In run 1 nothing comes back from the end of the chain, so each port sees one wave only.
    """
    eps = lossy_permittivity(EPS, conductivity, F, DT)
    s, runs = chain_s(chain_eps(eps, eps))
    gamma = 1j * yee_line_wavenumber(F, eps, DZ, DT)
    through = np.exp(-gamma * (DUT_END - DUT_START) * DZ)
    np.testing.assert_allclose(s[:, 0, 0], 0, atol=1e-12)
    np.testing.assert_allclose(s[:, 1, 1], 0, atol=1e-12)
    np.testing.assert_allclose(s[:, 1, 0], through, rtol=1e-12)
    np.testing.assert_allclose(s[:, 0, 1], through, rtol=1e-12)
    np.testing.assert_allclose(runs[0][0].reflection, 0, atol=1e-12)
    np.testing.assert_allclose(runs[0][1].forward, 0, atol=1e-12)  # nothing toward the DUT
    for fit in runs[0] + runs[1]:
        np.testing.assert_allclose(fit.zc, Z_AIR / np.sqrt(eps), rtol=1e-12)


@pytest.mark.parametrize("eps_dut", [2.2, 10.0])
@pytest.mark.parametrize("conductivity", [0.0, SIGMA])
def test_chain_with_a_section_against_the_ideal_junction(eps_dut, conductivity):
    """10 mm of eps_dut in the line of eps_r 4.2; 2.2 is the DUT of T5 in the Phase 3 validation.

    The chain is exact: at a plane between two sections V is the same on both sides, and the
    currents of the two lines' waves there, cosh(gamma dz / 2) I, are equal (half a cell of each
    section belongs to the plane). So the chain is the ideal junction of two lines whose
    impedances are Zc / cosh(gamma dz / 2), and S must equal that to rounding.

    The ideal junction with Zc itself, the T5b reference, misses the ratio
    cosh(gamma_1 dz / 2) / cosh(gamma_2 dz / 2) of the two factors. To first order the DUT's two
    ends then reflect at most |ratio - 1| / 2 each, so S differs from that reference by up to
    |ratio - 1|, 1.3e-3 for eps_r 10 at 20 GHz.
    """
    eps_line = lossy_permittivity(EPS, conductivity, F, DT)
    eps_section = lossy_permittivity(eps_dut, conductivity, F, DT)
    s, _ = chain_s(chain_eps(eps_line, eps_section))

    length = (DUT_END - DUT_START) * DZ
    gamma_line = 1j * yee_line_wavenumber(F, eps_line, DZ, DT)
    gamma_section = 1j * yee_line_wavenumber(F, eps_section, DZ, DT)
    zc_line, zc_section = Z_AIR / np.sqrt(eps_line), Z_AIR / np.sqrt(eps_section)
    half_line, half_section = np.cosh(gamma_line * DZ / 2), np.cosh(gamma_section * DZ / 2)

    junction = abcd_to_s(
        line_abcd(gamma_section, zc_section / half_section, length), zc_line / half_line
    )
    np.testing.assert_allclose(s, junction, rtol=0, atol=1e-12)
    assert np.max(abs(s[:, 0, 0])) > 0.25  # the section is a real mismatch

    ideal = abcd_to_s(line_abcd(gamma_section, zc_section, length), zc_line)
    difference = np.max(abs(s - ideal), axis=(1, 2))
    ratio = abs(half_line / half_section - 1)
    assert np.all(difference <= ratio)
    assert np.max(difference) > 0.5 * np.max(ratio)  # the junction term is really there
    if eps_dut == 10.0 and not conductivity:
        assert ratio[-1] == pytest.approx(1.28e-3, rel=0.01)


# ---- T3 of the Phase 3 validation: the measurement chain and four ways to get it wrong ----------
#
# Time records as a solver writes them: V (from Ey) for (n + 1) dt, I (from h) for (n + 1/2) dt.
# They are periodic in 1 ns, so their transforms at whole GHz are exact. The data have a reflection
# of 1e-2 at the reference plane. Each mistake must change the result at 20 GHz by more than 1e-3,
# while the correct chain is exact to 1e-10. The correct chain is a round trip through the same
# probe_offset values, so it does not show that these values are right: test_signals does that.

F_T3 = np.arange(1, 21) * 1e9


def records_with_spectra(spectra, offset):
    """Real records whose spectrum(record, DT, F_T3, offset) is spectra (rows = records)."""
    bins = np.rint(F_T3 / 1e9).astype(int)  # bin m of a 1 ns period is m GHz
    shifted = np.zeros((len(spectra), STEPS_PER_NS // 2 + 1), dtype=complex)
    shifted[:, bins] = spectra * np.exp(2j * np.pi * bins * offset / STEPS_PER_NS) / DT
    return np.fft.irfft(shifted, STEPS_PER_NS, axis=-1)


def spectra_of(records, offset):
    return np.array([spectrum(record, DT, F_T3, offset) for record in records])


@pytest.fixture(scope="module")
def t3_records():
    reference = REFERENCE[1]
    v, i = line_records(F_T3, EPS, 1.0, 1e-2j, reference_z=reference, direction=1)
    v_records = records_with_spectra(v[PLANES], probe_offset("Ey"))
    i_records = records_with_spectra(i[PLANES], probe_offset("Hx"))
    return v_records, i_records, reference


def t3_error(zc, forward, backward):
    """Largest deviation at 20 GHz, relative to the true Zc and A."""
    return max(abs(zc / 50 - 1), abs(forward - 1), abs(backward - 1e-2j))


def test_t3_correct_chain(t3_records):
    v_records, i_records, reference = t3_records
    v = spectra_of(v_records, probe_offset("Ey"))
    i = spectra_of(i_records, probe_offset("Hx"))
    fit = fit_port(
        F_T3,
        v,
        PLANES * DZ,
        i,
        PLANES * DZ + DZ / 2,
        reference_z=reference,
        direction=1,
        dz=DZ,
        dt=DT,
    )
    errors = [t3_error(fit.zc[n], fit.forward[n], fit.backward[n]) for n in range(len(F_T3))]
    assert max(errors) < 1e-10


def test_t3_mistakes_are_seen(t3_records):
    v_records, i_records, reference = t3_records
    v = spectra_of(v_records, probe_offset("Ey"))
    i = spectra_of(i_records, probe_offset("Hx"))
    kwargs = {"reference_z": reference, "direction": 1, "dz": DZ, "dt": DT}

    # 1. h taken as if it were recorded at the times of E.
    i_late = spectra_of(i_records, probe_offset("Ey"))
    fit = fit_port(F_T3, v, PLANES * DZ, i_late, PLANES * DZ + DZ / 2, **kwargs)
    assert t3_error(fit.zc[-1], fit.forward[-1], fit.backward[-1]) > 1e-3

    # 2. The current taken to be at the planes of V instead of half a step further.
    fit = fit_port(F_T3, v, PLANES * DZ, i, PLANES * DZ, **kwargs)
    assert t3_error(fit.zc[-1], fit.forward[-1], fit.backward[-1]) > 1e-3

    # 3. The waves split with the continuous beta instead of the one of the grid.
    u = PLANES * DZ - reference
    continuous = 1j * 2 * np.pi * F_T3 * np.sqrt(EPS) / C0
    forward, backward = split_waves(v, u, continuous)
    assert t3_error(50, forward[-1], backward[-1]) > 1e-3

    # 4. Zc as V / I at a single plane, here the last one, 1 mm before the DUT. Compared with the
    # same estimate on a line without the reflection, so that only the reflection counts, not the
    # half step between V and I.
    matched_v, matched_i = line_records(F_T3, EPS, 1.0, 0.0, reference_z=reference, direction=1)
    matched = matched_v[PLANES[-1], -1] / matched_i[PLANES[-1], -1]
    assert abs(v[-1, -1] / i[-1, -1] / matched - 1) > 1e-3
