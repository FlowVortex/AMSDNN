"""Deterministic oscillatory waveforms.

Random choices are made by the caller. These functions only render a waveform
from parameters that have already been drawn. The phase integral matches the
discrete rule ``phi[0] = phi0`` and
``phi[n] = phi0 + (2π / fs) * cumsum(f[:-1])``.
"""

from __future__ import annotations

import math

import numpy as np

from amsdnn.generator.errors import RetrySample


def integrate_phase(
    instantaneous_hz: np.ndarray, sampling_rate: float, phi0: float
) -> np.ndarray:
    """Integrate instantaneous frequency into a phase sequence of the same length."""

    frequency = np.asarray(instantaneous_hz, dtype=np.float64)
    phase = np.empty(frequency.shape, dtype=np.float64)
    if frequency.size == 0:
        return phase
    phase[0] = float(phi0)
    if frequency.size > 1:
        phase[1:] = float(phi0) + (2.0 * math.pi / float(sampling_rate)) * np.cumsum(
            frequency[:-1]
        )
    return phase


def time_axis(length: int, sampling_rate: float) -> np.ndarray:
    """Return ``n / fs`` for ``n = 0, ..., N - 1``."""

    return np.arange(int(length), dtype=np.float64) / float(sampling_rate)


def sine_wave(
    length: int,
    sampling_rate: float,
    frequency_hz: float,
    phase: float,
    rms: float,
) -> np.ndarray:
    """Render ``A sin(2π f n / fs + phase)`` scaled to the requested RMS.

    The amplitude and frequency are constant. There is no extra envelope.
    """

    time = time_axis(length, sampling_rate)
    unit = np.sin(2.0 * math.pi * float(frequency_hz) * time + float(phase))
    return _scale_rms(unit, rms)


def _cycle(
    length: int, sampling_rate: float, frequency_hz: float, phase: float
) -> np.ndarray:
    """Map time and a radian phase onto the unit interval of one period."""

    time = time_axis(length, sampling_rate)
    return np.mod(float(frequency_hz) * time + float(phase) / (2.0 * math.pi), 1.0)


def sawtooth_wave(
    length: int,
    sampling_rate: float,
    frequency_hz: float,
    phase: float,
    rms: float,
) -> np.ndarray:
    """Render a rising sawtooth scaled to the requested RMS.

    Within each period the wave climbs linearly from -1 to +1, then jumps
    back to -1. ``phase`` is in radians and shifts the waveform by that
    fraction of a cycle. This is the same ramp used by the sawtooth example.
    """

    unit = 2.0 * _cycle(length, sampling_rate, frequency_hz, phase) - 1.0
    return _scale_rms(unit, rms)


def triangle_wave(
    length: int,
    sampling_rate: float,
    frequency_hz: float,
    phase: float,
    rms: float,
) -> np.ndarray:
    """Render a symmetric triangle wave scaled to the requested RMS.

    The wave rises linearly from -1 to +1 over the first half period and
    falls linearly from +1 to -1 over the second half. ``phase`` is in
    radians.
    """

    cycle = _cycle(length, sampling_rate, frequency_hz, phase)
    unit = np.where(cycle < 0.5, 4.0 * cycle - 1.0, 3.0 - 4.0 * cycle)
    return _scale_rms(unit, rms)


def amplitude_modulated(
    length: int,
    sampling_rate: float,
    frequency_hz: float,
    phase: float,
    rms: float,
    depth: float,
    cycles: float,
    envelope_phase: float,
) -> np.ndarray:
    """Render a constant-frequency carrier with a slow sinusoidal envelope."""

    time = time_axis(length, sampling_rate)
    duration = max(float(length) / float(sampling_rate), 1e-12)
    envelope = 1.0 + float(depth) * np.sin(
        2.0 * math.pi * float(cycles) * time / duration + float(envelope_phase)
    )
    envelope = np.clip(envelope, 0.0, None)
    carrier = np.sin(2.0 * math.pi * float(frequency_hz) * time + float(phase))
    return _scale_rms(envelope * carrier, rms)


def frequency_modulated(
    length: int,
    sampling_rate: float,
    center_hz: float,
    deviation_hz: float,
    cycles: float,
    phase: float,
    modulation_phase: float,
    rms: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Render sinusoidal FM and return the waveform and instantaneous frequency."""

    time = time_axis(length, sampling_rate)
    duration = max(float(length) / float(sampling_rate), 1e-12)
    instantaneous = float(center_hz) + float(deviation_hz) * np.sin(
        2.0 * math.pi * float(cycles) * time / duration + float(modulation_phase)
    )
    phase_seq = integrate_phase(instantaneous, sampling_rate, phase)
    return _scale_rms(np.sin(phase_seq), rms), instantaneous


def chirp_wave(
    length: int,
    sampling_rate: float,
    start_hz: float,
    stop_hz: float,
    order: int,
    phase: float,
    rms: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Render a linear or quadratic chirp.

    ``order`` is 1 or 2. The instantaneous frequency stays between the endpoints.
    """

    grid = np.linspace(0.0, 1.0, int(length))
    if int(order) == 1:
        instantaneous = float(start_hz) + (float(stop_hz) - float(start_hz)) * grid
    elif int(order) == 2:
        instantaneous = float(start_hz) + (float(stop_hz) - float(start_hz)) * grid**2
    else:
        raise RetrySample(f"unsupported chirp order {order}")
    phase_seq = integrate_phase(instantaneous, sampling_rate, phase)
    return _scale_rms(np.sin(phase_seq), rms), instantaneous


def intermittent_wave(
    length: int,
    sampling_rate: float,
    frequency_hz: float,
    phase: float,
    rms: float,
    start: int,
    width: int,
    edge: int,
) -> np.ndarray:
    """Render a constant-frequency oscillation under a smooth finite window."""

    window = np.zeros(int(length), dtype=np.float64)
    start = int(start)
    width = int(width)
    edge = max(1, min(int(edge), max(width // 2, 1)))
    ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, edge)))
    piece = np.ones(width, dtype=np.float64)
    piece[:edge] = ramp
    piece[-edge:] = ramp[::-1]
    window[start : start + width] = piece
    time = time_axis(length, sampling_rate)
    carrier = np.sin(2.0 * math.pi * float(frequency_hz) * time + float(phase))
    return _scale_rms(window * carrier, rms)


def trend_wave(length: int, family: str, rms: float) -> np.ndarray:
    """Render a centered linear or quadratic trend scaled to ``rms``."""

    grid = np.linspace(-1.0, 1.0, int(length))
    if family == "linear_trend":
        shape = grid - np.mean(grid)
    elif family == "quadratic_trend":
        shape = grid**2
        shape = shape - np.mean(shape)
    else:
        raise RetrySample(f"unsupported trend family {family}")
    return _scale_rms(shape, rms)


def apply_delay(waveform: np.ndarray, delay_samples: float) -> np.ndarray:
    """Shift a waveform by a fixed number of samples.

    Samples that fall off the end are filled with the nearest edge sample so
    the delay does not punch a hole in the record.
    """

    values = np.asarray(waveform, dtype=np.float64)
    delay = float(delay_samples)
    if values.size == 0 or delay == 0.0:
        return values.copy()
    positions = np.arange(values.size, dtype=np.float64) - delay
    grid = np.arange(values.size, dtype=np.float64)
    return np.interp(
        positions, grid, values, left=float(values[0]), right=float(values[-1])
    )


def _scale_rms(waveform: np.ndarray, rms: float) -> np.ndarray:
    measured = float(np.sqrt(np.mean(np.square(waveform))))
    if not np.isfinite(measured) or measured <= 0.0:
        raise RetrySample("waveform has no energy to scale")
    if not np.isfinite(rms) or float(rms) <= 0.0:
        raise RetrySample("target RMS must be positive")
    return np.asarray(waveform, dtype=np.float64) * (float(rms) / measured)
