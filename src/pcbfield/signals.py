"""Waveforms for exciting a simulation, and tools for analysing recorded signals."""

import numpy as np


def gaussian_pulse(dt, steps, bandwidth):
    """Differentiated Gaussian with a peak value of 1 and no DC part.

    Its spectrum peaks at 0.39 times `bandwidth` and is 16 dB lower at `bandwidth`.
    """
    width = 0.58 / bandwidth
    t = np.arange(steps) * dt - 4.5 * width
    return -np.sqrt(2 * np.e) * t / width * np.exp(-((t / width) ** 2))


def spectrum(signal, dt, frequencies, offset=0.0):
    """Fourier transform of a recorded signal at the given frequencies.

    Entry n of the signal belongs to the time (n + offset) dt. The offset matters when signals
    recorded at different times are compared: a solver records E and h half a step apart, and
    without it their ratio would have a phase error of pi f dt.
    """
    t = (np.arange(len(signal)) + offset) * dt
    return np.array([np.sum(signal * np.exp(-2j * np.pi * f * t)) for f in frequencies]) * dt


def probe_offset(field):
    """Offset for `spectrum` of a probe of this field component, recorded by an FDTD solver.

    Time step n updates h, then E, then records. So entry n of a record is E at (n + 1) dt, and h
    at (n + 1/2) dt.
    """
    if field in ("Ex", "Ey", "Ez"):
        return 1.0
    if field in ("Hx", "Hy", "Hz"):
        return 0.5
    raise ValueError(f"unknown field component {field!r}")


def bell_window(length):
    """Fades a record in and out, which keeps a strong line from leaking into its surroundings."""
    return np.exp(-0.5 * ((np.arange(length) - length / 2) / (length / 8)) ** 2)


def fade_out(length):
    """1 in the first half of a record, then falling smoothly to 0 at its end."""
    second_half = np.clip(np.arange(length) / length * 2 - 1, 0, 1)
    return np.cos(np.pi / 2 * second_half) ** 2


def strongest_frequency(signal, dt, low, high):
    """Frequency of the strongest oscillation between low and high, for a signal that rings on.

    The window keeps strong neighboring lines from leaking in. Near a line its spectrum is nearly a
    parabola on a logarithmic scale, so three samples around the peak locate the line far more
    precisely than the spacing of the samples.
    """
    size = 4 * len(signal)
    amplitude = np.abs(np.fft.rfft(signal * bell_window(len(signal)), size))
    frequencies = np.fft.rfftfreq(size, dt)
    # Only true peaks count. The largest value could be the slope of a line outside of the band.
    is_peak = np.zeros(len(amplitude), dtype=bool)
    is_peak[1:-1] = (amplitude[1:-1] > amplitude[:-2]) & (amplitude[1:-1] > amplitude[2:])
    peaks = np.flatnonzero(is_peak & (frequencies > low) & (frequencies < high))
    if len(peaks) == 0:
        raise ValueError("the spectrum has no peak in this band")
    peak = peaks[np.argmax(amplitude[peaks])]
    left, middle, right = np.log(amplitude[peak - 1 : peak + 2])
    shift = (left - right) / (2 * (left - 2 * middle + right))
    return (peak + shift) * frequencies[1]
