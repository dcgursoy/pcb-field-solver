"""Formulas for lines along z on a Yee grid (Phase 3), checked against Phase 2 and the solver."""

import numpy as np
import pytest
from scipy.constants import epsilon_0

from pcbfield import fdtd_cases
from pcbfield.fdtd_model import C0, FdtdModel
from pcbfield.fdtd_numpy import NumpyFdtd
from pcbfield.fdtd_theory import (
    corrected_eps_eff,
    discrete_line,
    lossy_permittivity,
    yee_frequency,
    yee_line_wavenumber,
)

MM = 1e-3
DZ = 0.1 * MM
# Time step of a Phase 3 line model with 20 um cells across the line, at 0.99 of the limit.
DT = 0.99 / (C0 * np.sqrt(2 / (0.02 * MM) ** 2 + 1 / DZ**2))
F = np.linspace(1e9, 20e9, 77)
SIGMA = 0.0467  # S/m, the lossy stripline of the Phase 3 validation


def test_line_wavenumber_reduces_to_yee_frequency():
    """With eps = 1 a wave along z is a plane wave, whose frequency yee_frequency gives.

    Also for 1 mm steps, where the wave has only 15 steps per wavelength at 20 GHz.
    """
    for dz in (DZ, MM):
        dt = 0.99 / (C0 * np.sqrt(2 / (0.02 * MM) ** 2 + 1 / dz**2))
        beta = yee_line_wavenumber(F, 1.0, dz, dt)
        cell = (0.02 * MM, 0.02 * MM, dz)
        on_grid = [yee_frequency([0, 0, b], cell, dt) for b in beta]
        np.testing.assert_allclose(on_grid, F, rtol=1e-12)


def test_line_wavenumber_and_correction_match_a_plane_wave_in_a_dielectric():
    """The NumPy solver's plane wave in eps_r 4.2, with 8 to 20 cells of 1 mm per wavelength.

    A plane wave is the simplest line. Its measured beta must follow yee_line_wavenumber, and
    corrected_eps_eff must take it back to 4.2. Without the steps both would be off by percents.
    """
    eps_r = 4.2
    frequencies = C0 / np.sqrt(eps_r) / (MM * np.array([20.0, 12.0, 8.0]))
    speed, dt = fdtd_cases.plane_wave_speed(NumpyFdtd, frequencies, eps_r=eps_r)
    measured = 2 * np.pi * frequencies / speed
    np.testing.assert_allclose(yee_line_wavenumber(frequencies, eps_r, MM, dt), measured, rtol=1e-4)
    np.testing.assert_allclose(
        corrected_eps_eff(1j * measured, frequencies, MM, dt), eps_r, rtol=2e-4
    )
    continuous = 2 * np.pi * frequencies * np.sqrt(eps_r) / C0
    assert abs(measured[-1] / continuous[-1] - 1) > 1e-2
    raw = (C0 * measured / (2 * np.pi * frequencies)) ** 2
    assert abs(raw[-1] / eps_r - 1) > 1e-2


@pytest.mark.parametrize("eps", [1.0, 4.2, 10.2, lossy_permittivity(4.2, SIGMA, F, DT)])
def test_corrected_eps_eff_inverts_yee_line_wavenumber(eps):
    beta = yee_line_wavenumber(F, eps, DZ, DT)
    np.testing.assert_allclose(corrected_eps_eff(1j * beta, F, DZ, DT), eps, rtol=1e-12)


def test_uncorrected_eps_eff_has_the_stated_error():
    """-(c gamma / omega)^2 is off by ((beta dz)^2 - (omega dt)^2) / 12, to leading order."""
    eps = 4.2
    beta = yee_line_wavenumber(F, eps, DZ, DT)
    omega = 2 * np.pi * F
    raw = (C0 * beta / omega) ** 2
    stated = ((beta * DZ) ** 2 - (omega * DT) ** 2) / 12
    np.testing.assert_allclose(raw / eps - 1, stated, rtol=2e-3)
    assert stated[-1] > 5e-4  # what the correction removes at 20 GHz


def test_line_wavenumber_refuses_waves_too_short_for_the_steps():
    """beta dz = pi (two steps per wavelength) where sin(omega dt / 2) = c dt / (dz sqrt(eps))."""
    limit = np.arcsin(C0 * DT / (DZ * np.sqrt(4.2))) / (np.pi * DT)
    assert yee_line_wavenumber(0.999 * limit, 4.2, DZ, DT) * DZ == pytest.approx(np.pi, rel=0.05)
    with pytest.raises(ValueError, match="too short"):
        yee_line_wavenumber(F.tolist() + [1.001 * limit], 4.2, DZ, DT)


@pytest.mark.parametrize("conductivity", [0.0, SIGMA])
def test_line_wavenumber_refuses_too_short_waves_for_a_complex_eps(conductivity):
    """The guard must not depend on the dtype of eps: a complex eps past the limit is refused too.

    Without it arcsin returns a growing wave (Im beta > 0) for 4.2 + 0j.
    """
    limit = np.arcsin(C0 * DT / (DZ * np.sqrt(4.2))) / (np.pi * DT)
    eps = lossy_permittivity(4.2, conductivity, 1.2 * limit, DT)
    assert np.iscomplexobj(eps)
    with pytest.raises(ValueError, match="too short"):
        yee_line_wavenumber(1.2 * limit, eps, DZ, DT)


@pytest.mark.parametrize("eps_r", [1.0, 4.2, 10.2])
@pytest.mark.parametrize("conductivity", [SIGMA, 50.0])
def test_lossy_permittivity_matches_the_update_of_the_solver(eps_r, conductivity):
    """Directly from the coefficients ca, cb that the solvers use, E_new = ca E_old + cb curl h.

    For E ~ exp(j omega n dt) and curl h ~ exp(j omega (n + 1/2) dt) the update reads
    (exp(j omega dt / 2) - ca exp(-j omega dt / 2)) E = cb curl h. lossy_permittivity must turn
    this into the lossless form j (omega~ / c) eps E = curl h. The 1 mm cells make omega dt large
    enough at 20 GHz (0.24) that the factor cos(omega dt / 2) shows.
    """
    model = FdtdModel(*(np.arange(5) * MM,) * 3, boundaries="pec")
    model.add_dielectric(*((-np.inf, np.inf),) * 3, eps_r, conductivity)
    ca, cb = (coefficient[2, 2, 2] for coefficient in model.e_coefficients()["Ez"])
    half = np.pi * F * model.dt
    omega_tilde = 2 / model.dt * np.sin(half)
    from_update = (np.exp(1j * half) - ca * np.exp(-1j * half)) / (cb * 1j * omega_tilde / C0)
    np.testing.assert_allclose(
        lossy_permittivity(eps_r, conductivity, F, model.dt), from_update, rtol=1e-12
    )


def test_lossy_permittivity_tends_to_the_continuous_one():
    continuous = 4.2 - 1j * SIGMA / (epsilon_0 * 2 * np.pi * F)
    np.testing.assert_allclose(lossy_permittivity(4.2, SIGMA, F, 1e-20), continuous, rtol=1e-9)
    np.testing.assert_allclose(lossy_permittivity(4.2, 0.0, F, DT), 4.2, rtol=0)


def test_lossy_line_wavenumber_takes_the_decaying_branch():
    """beta = beta' - j alpha with beta', alpha > 0: exp(-j beta z) runs and decays toward +z.

    For small steps it tends to the continuous omega/c sqrt(eps) with the principal square root.
    """
    eps = lossy_permittivity(4.2, SIGMA, F, DT)
    beta = yee_line_wavenumber(F, eps, DZ, DT)
    assert np.all(beta.real > 0)
    assert np.all(beta.imag < 0)
    np.testing.assert_array_less(0, (1j * beta).real)  # Re gamma > 0

    fine_dz, fine_dt = 1e-9, 1e-20
    fine = yee_line_wavenumber(F, lossy_permittivity(4.2, SIGMA, F, fine_dt), fine_dz, fine_dt)
    continuous = 2 * np.pi * F / C0 * np.sqrt(4.2 - 1j * SIGMA / (epsilon_0 * 2 * np.pi * F))
    np.testing.assert_allclose(fine, continuous, rtol=1e-9)


# ---- the chain of a line with sections along z (discrete_line) ----------------------------------

Z_AIR = 100.0  # ohm, of the line with air
C_AIR = 1 / (C0 * Z_AIR)  # its capacitance per length


@pytest.mark.parametrize("eps", [4.2, lossy_permittivity(4.2, SIGMA, F, DT)])
def test_discrete_line_of_one_section_is_a_single_wave(eps):
    """Where the chain has the same eps as at its end, it carries exp(-gamma z) alone, with the
    grid's gamma and Zc = Z_air / sqrt(eps). So nothing comes back from the end of the chain.

    The first 50 planes have eps_r 10.2 instead. They must not matter for the planes from 50 on,
    and they make sure that the end condition takes eps from the last plane, not the first.
    """
    planes = 200
    if np.ndim(eps) == 0:
        eps_nodes = np.full(planes, eps)  # one value for all frequencies
    else:
        eps_nodes = np.tile(eps, (planes, 1))  # a column per frequency
    eps_nodes[:50] = 10.2
    voltage, current = discrete_line(eps_nodes, C_AIR, DZ, DT, F)
    gamma = 1j * yee_line_wavenumber(F, eps, DZ, DT)
    z = (np.arange(50, planes) - (planes - 1))[:, None] * DZ  # 0 at the last plane
    np.testing.assert_allclose(voltage[50:], np.exp(-gamma * z), rtol=1e-11)
    np.testing.assert_allclose(
        current[50:], np.exp(-gamma * (z + DZ / 2)) * np.sqrt(eps) / Z_AIR, rtol=1e-11
    )
    # Before plane 50 the chain is really another line.
    single = np.exp(-gamma * (0 - (planes - 1)) * DZ)
    assert np.max(abs(voltage[0] - single)) > 0.1


@pytest.mark.parametrize("lossy", [False, True])
def test_discrete_line_goes_on_as_its_last_plane(lossy):
    """A chain whose last plane differs from the one before it: the line behind the last plane
    must go on with the eps of that plane alone.

    So 100 planes of 4.2 and one of 2.2 must give, up to one factor per frequency, the first 101
    planes of the same chain followed by 60 more planes of 2.2.
    """
    a, b = (4.2, 2.2)
    if lossy:
        a, b = lossy_permittivity(a, SIGMA, F, DT), lossy_permittivity(b, SIGMA, F, DT)
    short = np.array([a] * 100 + [b])
    long = np.array([a] * 100 + [b] * 61)
    v_short, i_short = discrete_line(short, C_AIR, DZ, DT, F)
    v_long, i_long = discrete_line(long, C_AIR, DZ, DT, F)
    scale = v_long[100]  # V = 1 at plane 100 in the short chain
    np.testing.assert_allclose(v_long[:101] / scale, v_short, rtol=1e-11)
    np.testing.assert_allclose(i_long[:101] / scale, i_short, rtol=1e-11)


def test_discrete_line_takes_the_permittivity_of_the_solver_edges():
    """eps_nodes as discrete_line describes them, checked against the coefficients of the solver.

    Cells 3 to 5 along z hold a lossy eps_r 2.2, the others a lossy 4.2. An Ex edge at plane k
    must then have the update of eps_nodes[k]: 4.2 outside, the mean of the two at the planes 3 and
    6 between them, and 2.2 inside. The update is turned into a permittivity as in the test of
    lossy_permittivity.
    """
    model = FdtdModel(np.arange(5) * MM, np.arange(5) * MM, np.arange(9) * MM, boundaries="pec")
    model.add_dielectric(*((-np.inf, np.inf),) * 3, 4.2, SIGMA)
    model.add_dielectric((-np.inf, np.inf), (-np.inf, np.inf), (3 * MM, 6 * MM), 2.2, 3 * SIGMA)
    outer = lossy_permittivity(4.2, SIGMA, F, model.dt)
    inner = lossy_permittivity(2.2, 3 * SIGMA, F, model.dt)
    between = (outer + inner) / 2
    eps_nodes = {1: outer, 2: outer, 3: between, 4: inner, 5: inner, 6: between, 7: outer}

    ca, cb = model.e_coefficients()["Ex"]
    half = np.pi * F * model.dt
    omega_tilde = 2 / model.dt * np.sin(half)
    for k, eps in eps_nodes.items():  # planes 0 and 8 are the conducting walls
        a, b = ca[1, 2, k], cb[1, 2, k]
        from_update = (np.exp(1j * half) - a * np.exp(-1j * half)) / (b * 1j * omega_tilde / C0)
        np.testing.assert_allclose(from_update, eps, rtol=1e-12)
