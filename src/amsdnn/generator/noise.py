"""Noise coloring and per-channel SNR scaling.

Coloring and channel correlation are applied first. The target SNR then
rescales each channel from the measured reference power and the measured
noise power. The reference is never the sum of component powers.
"""

from __future__ import annotations

import numpy as np

from amsdnn.generator.errors import RetrySample


def color_noise(
    length: int,
    sampling_rate: float,
    family: str,
    exponent: float,
    rng: np.random.RandomState,
) -> np.ndarray:
    """Draw one real noise sequence.

    ``gaussian_white`` is white. ``pink`` and ``colored`` shape a white
    spectrum by ``f ** (-exponent / 2)``. The DC bin uses the next positive
    frequency so the weight stays finite.
    """

    white = rng.normal(size=int(length))
    if family == "gaussian_white":
        return np.asarray(white, dtype=np.float64)
    if family not in ("pink", "colored"):
        raise RetrySample(f"unsupported noise family {family}")
    spectrum = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(int(length), d=1.0 / float(sampling_rate))
    regularized = np.array(freqs, dtype=np.float64, copy=True)
    if regularized.size > 1:
        regularized[0] = regularized[1]
    else:
        regularized[0] = 1.0
    amplitude = regularized ** (-0.5 * float(exponent))
    colored = np.fft.irfft(spectrum * amplitude, n=int(length))
    colored = colored - np.mean(colored)
    return np.asarray(colored, dtype=np.float64)


def correlate_channels(
    private: np.ndarray,
    shared_fraction: float,
    common: np.ndarray | None,
) -> np.ndarray:
    """Mix a shared sequence into per-channel noise.

    ``private`` has shape ``[C, N]``. ``common`` is ``[N]`` when the fraction
    is positive. Each channel is left unnormalized; SNR scaling sets the power.
    """

    values = np.asarray(private, dtype=np.float64)
    weight = float(shared_fraction)
    if weight <= 0.0:
        return values
    if common is None:
        raise RetrySample("shared noise was requested without a common sequence")
    shared = np.asarray(common, dtype=np.float64)
    mixed = np.sqrt(weight) * shared + np.sqrt(max(1.0 - weight, 0.0)) * values
    return np.asarray(mixed, dtype=np.float64)


def scale_channel_snr(
    noise: np.ndarray,
    reference: np.ndarray,
    snr_db: float,
) -> np.ndarray:
    """Scale one channel so its power matches ``snr_db`` against ``reference``."""

    reference_power = float(np.mean(np.square(reference)))
    noise_power = float(np.mean(np.square(noise)))
    if reference_power <= 0.0:
        raise RetrySample("SNR reference has no power")
    if noise_power <= 0.0:
        raise RetrySample("noise template has no power")
    factor = np.sqrt(reference_power / (noise_power * 10.0 ** (float(snr_db) / 10.0)))
    return np.asarray(noise, dtype=np.float64) * float(factor)


def measured_snr_db(reference: np.ndarray, noise: np.ndarray) -> float | None:
    """Return ``10 log10(P_ref / P_noise)`` for one channel, or ``None``."""

    reference_power = float(np.mean(np.square(np.asarray(reference, dtype=np.float64))))
    noise_power = float(np.mean(np.square(np.asarray(noise, dtype=np.float64))))
    if reference_power <= 0.0 or noise_power <= 0.0:
        return None
    return float(10.0 * np.log10(reference_power / noise_power))
