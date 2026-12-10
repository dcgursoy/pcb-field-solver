import numpy as np
import pytest

from pcbfield.fdtd_compiled import CompiledFdtd
from pcbfield.fdtd_model import C0, FdtdModel
from pcbfield.fdtd_numpy import NumpyFdtd
from pcbfield.signals import (
    gaussian_pulse,
    probe_offset,
    spectrum,
    strongest_frequency,
)

DT = 1e-12
T = np.arange(8000) * DT


def test_frequency_of_a_single_oscillation():
    signal = np.sin(2 * np.pi * 13.0123e9 * T + 0.4)
    assert strongest_frequency(signal, DT, 12e9, 14e9) == pytest.approx(13.0123e9, rel=1e-6)


def test_strong_line_outside_of_the_band_is_ignored():
    """Its slope reaches into the band and is higher there than the line that is looked for."""
    signal = np.sin(2 * np.pi * 13.0e9 * T) + 100 * np.sin(2 * np.pi * 13.8e9 * T)
    assert strongest_frequency(signal, DT, 12.5e9, 13.6e9) == pytest.approx(13.0e9, rel=1e-4)


def test_band_without_a_peak():
    with pytest.raises(ValueError, match="no peak"):
        strongest_frequency(np.exp(-T / 1e-9), DT, 1e6, 2e6)


def test_pulse_has_the_documented_spectrum():
    bandwidth = 20e9
    pulse = gaussian_pulse(DT, 4000, bandwidth)
    assert pulse.max() == pytest.approx(1, rel=1e-3)
    assert abs(pulse[0]) < 1e-6
    level = np.abs(spectrum(pulse, DT, [0, 0.39 * bandwidth, bandwidth]))
    assert level[0] < 1e-4 * level[1]
    assert 20 * np.log10(level[2] / level[1]) == pytest.approx(-16, abs=0.5)


@pytest.mark.parametrize("offset", [0.0, 0.37, 0.5, 1.0])
def test_spectrum_of_a_delayed_gaussian(offset):
    """exp(-((t - t0) / tau)^2) has the transform tau sqrt(pi) exp(-(pi f tau)^2) exp(-j 2 pi f t0).

    Sampled at (n + offset) dt. With 20 samples per tau the sum equals the integral to rounding.
    """
    tau, t0 = 20e-12, 150.3e-12
    t = (np.arange(400) + offset) * DT
    signal = np.exp(-(((t - t0) / tau) ** 2))
    f = np.linspace(0, 30e9, 31)
    exact = tau * np.sqrt(np.pi) * np.exp(-((np.pi * f * tau) ** 2) - 2j * np.pi * f * t0)
    error = np.abs(spectrum(signal, DT, f, offset) - exact)
    assert error.max() < 1e-12 * tau


def test_probe_offsets():
    assert [probe_offset(name) for name in ("Ex", "Ey", "Ez")] == [1.0, 1.0, 1.0]
    assert [probe_offset(name) for name in ("Hx", "Hy", "Hz")] == [0.5, 0.5, 0.5]
    with pytest.raises(ValueError, match="unknown field"):
        probe_offset("Jz")


SOLVERS = ["numpy", "cpu", pytest.param("cuda", marks=pytest.mark.cuda)]


def make_solver(request, device, model):
    """A float64 solver; the compiled ones skip the test where they cannot run."""
    if device == "numpy":
        return NumpyFdtd(model, np.float64)
    request.getfixturevalue("gpu" if device == "cuda" else "cuda_module")
    return CompiledFdtd(model, device, np.float64)


@pytest.mark.parametrize("device", SOLVERS)
def test_records_of_a_cavity_mode_belong_to_the_offset_times(request, device):
    """A cavity between two PEC walls in x, started in one of its modes on the grid.

    With k = m pi / L and sin(omega dt / 2) = c dt / d sin(k d / 2), the fields
        Ez(x, t) = sin(k x) cos(omega t)  and  hy(x + d/2, t) = cos(k x + k d / 2) sin(omega t)
    solve the update equations exactly, with Ez at whole steps and hy at half steps. So each
    record must equal them at the times (n + probe_offset) dt. This checks the absolute times;
    the test of the wave below only sees the half step between E and h.
    """
    n, cell, mode, probe, steps = 40, 1e-3, 3, 5, 200
    boundaries = (("pec", "pec"), ("pmc", "pmc"), ("pec", "pec"))
    model = FdtdModel(*(np.arange(m + 1) * cell for m in (n, 2, 2)), boundaries=boundaries)
    model.add_probe("e", "Ez", (probe, 1, 0))
    model.add_probe("h", "Hy", (probe, 1, 0))  # at x = (probe + 1/2) cell
    solver = make_solver(request, device, model)

    k = mode * np.pi / (n * cell)
    omega = 2 / model.dt * np.arcsin(C0 * model.dt / cell * np.sin(k * cell / 2))
    x = np.arange(n + 1)[:, None, None] * cell * np.ones(model.shape)
    _, cb = model.e_coefficients()["Ez"]
    solver.set_field("Ez", np.where(cb > 0, np.sin(k * x), 0.0))  # at t = 0
    hy = np.cos(k * (x + cell / 2)) * np.sin(-omega * model.dt / 2)  # at t = -dt/2
    hy[n] = 0  # index n of hy lies half a cell beyond the last wall
    solver.set_field("Hy", hy)
    solver.run(steps)

    t = np.arange(steps) * model.dt
    e = np.sin(k * probe * cell) * np.cos(omega * (t + probe_offset("Ez") * model.dt))
    h = np.cos(k * (probe + 0.5) * cell) * np.sin(omega * (t + probe_offset("Hy") * model.dt))
    assert np.abs(solver.probe("e") - e).max() < 1e-12
    assert np.abs(solver.probe("h") - h).max() < 1e-12


@pytest.mark.parametrize("device", SOLVERS)
def test_e_and_h_of_a_wave_agree_after_the_offsets(request, device):
    """A plane wave along x with Ez. Its h is recorded half a step later, half a cell further on.

    On the grid, -hy at x + d/2 is the mean of Ez at x and x + d divided by cos(beta d / 2), once
    both spectra refer to the same time. A wrong offset gives a phase of up to pi f dt, here
    0.12 rad at 20 GHz. The walls are 100 cells away, so nothing comes back before the record ends.
    """
    n, cell, source, probe, steps = 400, 1e-3, 100, 120, 300
    boundaries = (("pec", "pec"), ("pmc", "pmc"), ("pec", "pec"))
    model = FdtdModel(*(np.arange(m + 1) * cell for m in (n, 2, 2)), boundaries=boundaries)
    pulse = gaussian_pulse(model.dt, steps, bandwidth=30e9)
    model.add_source("Ez", (source, slice(None), slice(0, -1)), pulse)
    model.add_probe("e0", "Ez", (probe, 1, 0))
    model.add_probe("e1", "Ez", (probe + 1, 1, 0))
    model.add_probe("h", "Hy", (probe, 1, 0))  # at x = (probe + 1/2) cell
    solver = make_solver(request, device, model)
    solver.run(steps)

    f = np.linspace(1e9, 20e9, 20)
    e0, e1 = (
        spectrum(solver.probe(name), model.dt, f, probe_offset("Ez")) for name in ("e0", "e1")
    )
    h = spectrum(solver.probe("h"), model.dt, f, probe_offset("Hy"))
    # The wave on this grid: sin(beta d / 2) = d / (c dt) sin(omega dt / 2), as in one dimension.
    # The record ends while a faint ringing, 4e-10 of the peak, still passes. That leaves 1e-10.
    sin_half = cell / (C0 * model.dt) * np.sin(np.pi * f * model.dt)
    cos_half = np.sqrt(1 - sin_half**2)
    error = np.abs(-2 * h * cos_half / (e0 + e1) - 1)
    assert error.max() < 1e-9
