"""Formulas for lines along z on a Yee grid (Phase 3), checked against Phase 2 and the solver."""

import numpy as np
import pytest
from scipy.constants import epsilon_0

from pcbfield import fdtd_cases
from pcbfield.fdtd_model import C0, FdtdModel
from pcbfield.fdtd_numpy import NumpyFdtd
from pcbfield.fdtd_theory import (
    corrected_eps_eff,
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
