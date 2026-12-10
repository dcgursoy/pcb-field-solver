import numpy as np
import pytest

from pcbfield.signals import gaussian_pulse, spectrum, strongest_frequency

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
