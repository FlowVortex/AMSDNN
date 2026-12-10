"""Closed-form signals used to compare decompositions."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np


def _time_grid(seq_length: int, T: float = 1.0) -> np.ndarray:
    """
    Sample time uniformly on ``[0, T)``.

    The grid is ``t[n] = n * T / seq_length`` for
    ``n = 0, ..., seq_length - 1``. The sampling rate is
    ``seq_length / T``, and the right endpoint is excluded. This grid is a
    choice of this implementation. It does not reproduce the sampling of
    the source papers sample by sample.

    Arguments
    ----------
    seq_length
        Number of samples. Must be an integer of at least 2.
    T
        Duration in seconds. Must be a finite positive number.

    Returns
    -------
        Time in seconds, shape ``(seq_length,)``.

    Raises
    ------
    ValueError
        ``seq_length`` is not an integer of at least 2, or ``T`` is not a
        finite positive number.
    """
    if (
        isinstance(seq_length, (bool, np.bool_))
        or not isinstance(seq_length, (int, np.integer))
        or seq_length < 2
    ):
        raise ValueError("seq_length must be an integer of at least 2.")
    T = float(T)
    if not np.isfinite(T) or T <= 0:
        raise ValueError("T must be a finite positive number of seconds.")
    return np.linspace(0.0, T, seq_length, endpoint=False)


def idsd_signal_1(
    seq_length: int = 1000,
    T: float = 1.0,
    noise_std: float = 0.3,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build the IDSD example ``x_sig1(t)``: two components plus white noise.

    Source: Iris Huijben, Joël Karel, Ralf Peeters, and Pietro Bonizzi,
    "IDSD: Iterative Deep-Learning-Based Signal Decomposition",
    https://arxiv.org/abs/2608.27332.
    Author code: https://github.com/IamHuijben/IDSD.
    This function implements the given expression for ``x_sig1(t)`` and
    does not assign an equation number the source does not state.

    ``x(t) = (0.01 + 0.04 * t / T) * cos(2 * pi * 180 * t) + 0.3 * cos(2 * pi * (50 * t / T + 300) * t) + noise(t)``

    The source writes ``N(0, 0.3)``. That notation leaves open whether
    0.3 is a variance or a standard deviation. This function treats 0.3
    as the standard deviation, matching ``noise_sigma`` in the author
    code, where ``add_noise`` calls
    ``torch.normal(..., std=self.noise_sigma...)``:
    https://github.com/IamHuijben/IDSD/blob/main/data/signal_generator.py.
    Pass ``noise_std=np.sqrt(0.3)`` when 0.3 is read as a variance.

    The phase of the second component follows the expression above. Its
    instantaneous frequency is ``300 + 100 * t / T`` Hz, so on ``[0, T]``
    the sweep is 300–400 Hz. The default sampling rate is 1000 Hz. Keep
    the rate high enough when changing ``seq_length`` or ``T``.

    Time comes from ``_time_grid``: ``t[n] = n * T / N`` on ``[0, T)``.
    That grid and the noise draw are choices of this implementation. They
    do not reproduce the source paper sample by sample.

    Arguments
    ----------
    seq_length
        Number of samples. The sampling rate is ``seq_length / T``.
    T
        Duration in seconds, and the ``T`` in the factor ``t / T``.
    noise_std
        Standard deviation of the white Gaussian noise. The default is
        0.3. Set it to 0 for a noise-free example.
    seed
        Seed of a local random generator. The global NumPy random state
        stays unchanged.

    Returns
    -------
    t
        Time in seconds, shape ``(N,)``.
    signal
        Observed mixture, shape ``(N,)``.
    components
        Noise-free components, shape ``(2, N)``. Each row is one
        component. Row 0 is the amplitude-modulated 180 Hz tone, and
        row 1 is the chirp.
    noise
        Additive white Gaussian noise, shape ``(N,)``.

    ``signal`` equals ``components.sum(axis=0) + noise``.

    Raises
    ------
    ValueError
        ``seq_length`` is not an integer of at least 2, ``T`` is not a
        finite positive number, or ``noise_std`` is not a finite
        non-negative number.
    """
    t = _time_grid(seq_length, T)
    T = float(T)
    noise_std = float(noise_std)
    if not np.isfinite(noise_std) or noise_std < 0:
        raise ValueError("noise_std must be a finite non-negative number.")

    c1 = (0.01 + 0.04 * t / T) * np.cos(2 * np.pi * 180 * t)
    c2 = 0.3 * np.cos(2 * np.pi * (50 * t / T + 300) * t)
    components = np.stack([c1, c2], axis=0)

    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=noise_std, size=t.shape)
    signal = components.sum(axis=0) + noise
    return t, signal, components, noise


def vmd_signal_1(
    seq_length: int = 1000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build VMD Example 1: a linear trend plus two cosines, ``K = 3``.

    Source: Konstantin Dragomiretskiy and Dominique Zosso, "Variational
    Mode Decomposition", IEEE Transactions on Signal Processing, 62(3),
    531–544, 2014. DOI: 10.1109/TSP.2013.2288675,
    https://doi.org/10.1109/TSP.2013.2288675.
    This is Example 1, equation (34) of that journal version. Early
    preprints may number the same equation differently.

    ``f_sig1(t) = 6 * t + cos(8 * pi * t) + 0.5 * cos(40 * pi * t)``

    Time comes from ``_time_grid`` on ``[0, 1)``. That grid is a choice
    of this implementation and is not a sample-by-sample copy of the
    paper. The example has no added noise.

    Arguments
    ----------
    seq_length
        Number of samples on ``[0, 1)``.

    Returns
    -------
    t
        Time in seconds, shape ``(N,)``.
    signal
        Observed mixture, shape ``(N,)``.
    components
        Noise-free components, shape ``(3, N)``. The rows are the linear
        trend, the 4 Hz cosine, and the 20 Hz cosine.
    noise
        Zeros, shape ``(N,)``.

    ``signal`` equals ``components.sum(axis=0) + noise``.

    Raises
    ------
    ValueError
        ``seq_length`` is not an integer of at least 2.
    """
    t = _time_grid(seq_length)
    c1 = 6 * t
    c2 = np.cos(8 * np.pi * t)
    c3 = 0.5 * np.cos(40 * np.pi * t)

    components = np.stack([c1, c2, c3], axis=0)
    noise = np.zeros_like(t)
    signal = components.sum(axis=0)
    return t, signal, components, noise


def vmd_signal_2(
    seq_length: int = 1000,
    split_switch: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build VMD Example 2: a quadratic trend, a chirp, and a piecewise tone.

    Source: Konstantin Dragomiretskiy and Dominique Zosso, "Variational
    Mode Decomposition", IEEE Transactions on Signal Processing, 62(3),
    531–544, 2014. DOI: 10.1109/TSP.2013.2288675,
    https://doi.org/10.1109/TSP.2013.2288675.
    This is Example 2, equation (35) of that journal version. Early
    preprints may number the same equation differently.

    ``f_sig2(t) = 6 * t**2 + cos(10 * pi * t + 10 * pi * t**2) + c3(t)``

    ``c3(t) = cos(60 * pi * t)`` for ``t <= 0.5``, and
    ``c3(t) = cos(80 * pi * t - 10 * pi)`` for ``t > 0.5``.
    The source leaves ``t = 0.5`` unassigned. Both sides equal 1 there,
    so the sample belongs to the first piece. The ``-10 * pi`` phase
    term is kept.

    ``split_switch=False`` returns ``K = 3`` components: the quadratic
    trend, the 5–15 Hz chirp, and the tone that switches from 30 Hz to
    40 Hz. ``split_switch=True`` returns ``K = 4`` components by
    splitting that last tone into two rows, one for each half, with
    zeros elsewhere. The mixture is the same either way. The split
    matches a four-mode evaluation setting from the paper.

    Time comes from ``_time_grid`` on ``[0, 1)``. That grid is a choice
    of this implementation and is not a sample-by-sample copy of the
    paper. The example has no added noise.

    Arguments
    ----------
    seq_length
        Number of samples on ``[0, 1)``.
    split_switch
        When true, store the two halves of the piecewise tone as
        separate component rows.

    Returns
    -------
    t
        Time in seconds, shape ``(N,)``.
    signal
        Observed mixture, shape ``(N,)``.
    components
        Noise-free components, shape ``(3, N)`` or ``(4, N)`` when
        ``split_switch`` is true. Each row is one component.
    noise
        Zeros, shape ``(N,)``.

    ``signal`` equals ``components.sum(axis=0) + noise``.

    Raises
    ------
    ValueError
        ``seq_length`` is not an integer of at least 2.
    """
    t = _time_grid(seq_length)
    c1 = 6 * t**2
    c2 = np.cos(10 * np.pi * t + 10 * np.pi * t**2)

    first_half = t <= 0.5
    c3_left = np.where(first_half, np.cos(60 * np.pi * t), 0.0)
    c3_right = np.where(first_half, 0.0, np.cos(80 * np.pi * t - 10 * np.pi))

    if split_switch:
        components = np.stack([c1, c2, c3_left, c3_right], axis=0)
    else:
        components = np.stack([c1, c2, c3_left + c3_right], axis=0)

    noise = np.zeros_like(t)
    signal = components.sum(axis=0)
    return t, signal, components, noise


def vmd_signal_3(
    seq_length: int = 1000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build VMD Example 3: a low-frequency term plus an intrawave term.

    Source: Konstantin Dragomiretskiy and Dominique Zosso, "Variational
    Mode Decomposition", IEEE Transactions on Signal Processing, 62(3),
    531–544, 2014. DOI: 10.1109/TSP.2013.2288675,
    https://doi.org/10.1109/TSP.2013.2288675.
    This is Example 3, equation (36) of that journal version. Early
    preprints may number the same equation differently. ``K = 2``.

    ``f_sig3(t) = 1 / (1.2 + cos(2 * pi * t)) + cos(32 * pi * t + 0.2 * cos(64 * pi * t)) / (1.5 + sin(2 * pi * t))``

    The two summands are the ground-truth components: a low-frequency
    bell-shaped term, then an amplitude-modulated intrawave-FM term.
    Higher harmonics of the modulation stay inside the second component.

    Time comes from ``_time_grid`` on ``[0, 1)``. That grid is a choice
    of this implementation and is not a sample-by-sample copy of the
    paper. The example has no added noise.

    Arguments
    ----------
    seq_length
        Number of samples on ``[0, 1)``.

    Returns
    -------
    t
        Time in seconds, shape ``(N,)``.
    signal
        Observed mixture, shape ``(N,)``.
    components
        Noise-free components, shape ``(2, N)``. Row 0 is the
        low-frequency term, and row 1 is the intrawave term.
    noise
        Zeros, shape ``(N,)``.

    ``signal`` equals ``components.sum(axis=0) + noise``.

    Raises
    ------
    ValueError
        ``seq_length`` is not an integer of at least 2.
    """
    t = _time_grid(seq_length)
    c1 = 1.0 / (1.2 + np.cos(2 * np.pi * t))
    c2 = np.cos(32 * np.pi * t + 0.2 * np.cos(64 * np.pi * t)) / (
        1.5 + np.sin(2 * np.pi * t)
    )

    components = np.stack([c1, c2], axis=0)
    noise = np.zeros_like(t)
    signal = components.sum(axis=0)
    return t, signal, components, noise


def _harmonic_amplitude(frequency: float) -> float:
    """Amplitude used by the three-tone noise-robustness example."""

    return {2.0: 1.0, 24.0: 0.25, 288.0: 0.125}.get(float(frequency), 1.0)


def _harmonic(time: np.ndarray, frequency: float) -> np.ndarray:
    return _harmonic_amplitude(frequency) * np.cos(
        2.0 * np.pi * float(frequency) * time
    )


def test_univariate_noise_robustness(
    seq_length: int = 2048,
    frequencies: Sequence[float] = (2.0, 24.0, 288.0),
    noise_variance: float = 0.01,
    seed: Optional[int] = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build the noisy three-tone series used for the VMD noise example.

    ``f(t) = cos(4 π t) + (1/4) cos(48 π t) + (1/8) cos(576 π t) + η``
    on ``[0, 1)`` when ``frequencies`` keeps the default ``(2, 24, 288)`` Hz.
    Those three frequencies use amplitudes 1, 1/4, and 1/8. Any other
    frequency uses amplitude 1. ``noise_variance`` is the variance of ``η``,
    so the notebook value ``σ = 0.1`` is ``noise_variance=0.01``.

    Arguments
    ----------
    seq_length
        Number of samples. The sampling rate is ``seq_length`` hertz.
    frequencies
        Tone frequencies in hertz, in component order.
    noise_variance
        Variance of the white Gaussian noise. Zero gives a noise-free series.
    seed
        Seed of a local random generator. ``None`` draws a fresh sample.

    Returns
    -------
    t
        Time in seconds, shape ``(N,)``.
    signal
        Observed mixture, shape ``(N,)``.
    components
        Noise-free tones, shape ``(len(frequencies), N)``.
    noise
        Additive noise, shape ``(N,)``.

    ``signal`` equals ``components.sum(axis=0) + noise``.
    """

    tones = tuple(float(frequency) for frequency in frequencies)
    if len(tones) < 1:
        raise ValueError("frequencies must contain at least one tone")
    variance = float(noise_variance)
    if not np.isfinite(variance) or variance < 0.0:
        raise ValueError("noise_variance must be a finite non-negative number")
    time = _time_grid(seq_length)
    nyquist = 0.5 * float(seq_length)
    if any(frequency <= 0.0 or frequency >= nyquist for frequency in tones):
        raise ValueError("each frequency must lie strictly inside (0, seq_length / 2)")
    components = np.stack([_harmonic(time, frequency) for frequency in tones], axis=0)
    noise = np.random.default_rng(seed).normal(0.0, np.sqrt(variance), size=time.shape)
    signal = components.sum(axis=0) + noise
    return time, signal, components, noise


def test_multivariate_noise_robustness(
    seq_length: int = 2048,
    channel_frequencies: Optional[Sequence[Sequence[float]]] = None,
    noise_variance: float = 0.01,
    seed: Optional[int] = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[float, ...]]:
    """
    Build a multivariate copy of the noisy harmonic example.

    ``channel_frequencies`` has one inner list per channel. The default is
    two channels that share 2 Hz and 288 Hz, while the first channel omits
    the 24 Hz tone. Component rows follow the sorted unique frequencies, and
    a missing tone is a zero row. Noise is independent across channels and
    has variance ``noise_variance``.

    Arguments
    ----------
    seq_length
        Number of samples. The sampling rate is ``seq_length`` hertz.
    channel_frequencies
        Frequencies in hertz present on each channel. ``None`` uses
        ``((2, 288), (2, 24, 288))``.
    noise_variance
        Variance of the white Gaussian noise on every channel.
    seed
        Seed of a local random generator. ``None`` draws a fresh sample.

    Returns
    -------
    t
        Time in seconds, shape ``(N,)``.
    signal
        Observed mixture, shape ``(C, N)``.
    components
        Noise-free tones, shape ``(C, K, N)``. ``K`` is the number of unique
        frequencies, sorted from low to high.
    noise
        Additive noise, shape ``(C, N)``.
    frequencies
        The sorted unique frequencies, one entry per component row.

    ``signal`` equals ``components.sum(axis=1) + noise``.
    """

    if channel_frequencies is None:
        channel_frequencies = ((2.0, 288.0), (2.0, 24.0, 288.0))
    channels = tuple(
        tuple(float(frequency) for frequency in group) for group in channel_frequencies
    )
    if len(channels) < 1 or any(len(group) < 1 for group in channels):
        raise ValueError("each channel needs at least one frequency")
    variance = float(noise_variance)
    if not np.isfinite(variance) or variance < 0.0:
        raise ValueError("noise_variance must be a finite non-negative number")
    time = _time_grid(seq_length)
    nyquist = 0.5 * float(seq_length)
    frequencies = tuple(
        sorted({frequency for group in channels for frequency in group})
    )
    if any(frequency <= 0.0 or frequency >= nyquist for frequency in frequencies):
        raise ValueError("each frequency must lie strictly inside (0, seq_length / 2)")
    rendered = {frequency: _harmonic(time, frequency) for frequency in frequencies}
    components = np.zeros(
        (len(channels), len(frequencies), time.size), dtype=np.float64
    )
    for channel, group in enumerate(channels):
        for frequency in group:
            components[channel, frequencies.index(frequency)] = rendered[frequency]
    noise = np.random.default_rng(seed).normal(
        0.0, np.sqrt(variance), size=(len(channels), time.size)
    )
    signal = components.sum(axis=1) + noise
    return time, signal, components, noise, frequencies


def test_liner_trend_example(
    seq_length: int = 2048,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build VMD Example 1, a linear trend plus two cosines.

    ``f(t) = 6 t + cos(8 π t) + 0.5 cos(40 π t)`` on ``[0, 1)``.
    The rows are the line, the 4 Hz cosine, and the 20 Hz cosine.
    There is no added noise. ``seq_length`` sets both the length and the
    sampling rate in hertz.
    """

    return vmd_signal_1(seq_length)


def test_squared_trend_example(
    seq_length: int = 2048,
    split_switch: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build VMD Example 2, a quadratic trend, a chirp, and a switched tone.

    ``f(t) = 6 t² + cos(10 π t + 10 π t²) + c(t)`` on ``[0, 1)``.
    The chirp sweeps from 5 Hz to 15 Hz. ``c(t)`` is 30 Hz until ``t = 0.5``
    and 40 Hz after that. ``split_switch=False`` keeps that tone in one row.
    ``split_switch=True`` stores the two halves as separate rows. There is
    no added noise.
    """

    return vmd_signal_2(seq_length, split_switch=split_switch)


def test_sawtooth_signal(
    seq_length: int = 2048,
    frequencies: Sequence[float] = (10.0, 100.0),
    amplitudes: Sequence[float] = (2.0, 0.5),
    noise_std: float = 0.0,
    seed: Optional[int] = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build a sum of piecewise-linear sawtooth waves.

    Each entry of ``frequencies`` is one sawtooth, and the list length is
    the number of component rows. A sawtooth of frequency ``f`` rises
    linearly from ``-a`` to ``+a`` over each period ``1 / f``, then jumps
    back to ``-a``. This is the waveform in VMD Example 4, not a partial
    sine series. The defaults follow that example: 10 Hz at amplitude 2,
    plus 100 Hz at amplitude 0.5. ``amplitudes`` is aligned with
    ``frequencies``. ``noise_std`` is the standard deviation of optional
    white Gaussian noise and is zero by default.

    Arguments
    ----------
    seq_length
        Number of samples. The sampling rate is ``seq_length`` hertz.
    frequencies
        Sawtooth frequencies in hertz, in component order.
    amplitudes
        Peak amplitude of each sawtooth. The wave spans ``[-a, a)``.
    noise_std
        Standard deviation of the additive white noise.
    seed
        Seed of a local random generator. ``None`` draws a fresh sample.

    Returns
    -------
    t
        Time in seconds, shape ``(N,)``.
    signal
        Observed mixture, shape ``(N,)``.
    components
        Sawtooth waves, shape ``(len(frequencies), N)``.
    noise
        Additive noise, shape ``(N,)``.

    ``signal`` equals ``components.sum(axis=0) + noise``.
    """

    tones = tuple(float(frequency) for frequency in frequencies)
    scales = tuple(float(amplitude) for amplitude in amplitudes)
    if len(tones) < 1:
        raise ValueError("frequencies must contain at least one sawtooth")
    if len(scales) != len(tones):
        raise ValueError("amplitudes must have one entry per frequency")
    if any(not np.isfinite(amplitude) for amplitude in scales):
        raise ValueError("each amplitude must be a finite number")
    noise_scale = float(noise_std)
    if not np.isfinite(noise_scale) or noise_scale < 0.0:
        raise ValueError("noise_std must be a finite non-negative number")
    time = _time_grid(seq_length)
    nyquist = 0.5 * float(seq_length)
    if any(frequency <= 0.0 or frequency >= nyquist for frequency in tones):
        raise ValueError("each frequency must lie strictly inside (0, seq_length / 2)")
    components = np.stack(
        [
            amplitude * (2.0 * np.mod(frequency * time, 1.0) - 1.0)
            for frequency, amplitude in zip(tones, scales)
        ],
        axis=0,
    )
    noise = np.random.default_rng(seed).normal(0.0, noise_scale, size=time.shape)
    signal = components.sum(axis=0) + noise
    return time, signal, components, noise


def harmonic_beat_signal(
    seq_length: int = 1024,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build the three-tone beat used with the VMD harmonic example.

    ``f(t) = cos(4 π t) + 0.2 cos(48 π t) + 0.2 cos(50 π t)`` on ``[0, 1)``.
    The rows are 2 Hz, 24 Hz, and 25 Hz. The last two tones are 1 Hz apart,
    so their sum is one beat with a null at ``t = 0.5``. There is no added
    noise. ``seq_length`` sets both the length and the sampling rate in hertz.

    Returns
    -------
    t
        Time in seconds, shape ``(N,)``.
    signal
        Observed mixture, shape ``(N,)``.
    components
        Noise-free tones, shape ``(3, N)``.
    noise
        Zeros, shape ``(N,)``.

    ``signal`` equals ``components.sum(axis=0) + noise``.
    """

    time = _time_grid(seq_length)
    components = np.stack(
        [
            np.cos(4.0 * np.pi * time),
            0.2 * np.cos(48.0 * np.pi * time),
            0.2 * np.cos(50.0 * np.pi * time),
        ],
        axis=0,
    )
    noise = np.zeros_like(time)
    signal = components.sum(axis=0)
    return time, signal, components, noise


def sawtooth_cosine_signal(
    seq_length: int = 2048,
    saw_frequency: float = 10.0,
    saw_amplitude: float = 2.0,
    cosine_frequency: float = 128.0,
    cosine_amplitude: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build one sawtooth plus one cosine.

    ``f(t) = a_s * (2 * {f_s t} - 1) + a_c * cos(2 π f_c t)`` on ``[0, 1)``.
    ``{ }`` is the fractional part, so the sawtooth spans ``[-a_s, a_s)``.
    The defaults are a 10 Hz sawtooth of amplitude 2 and a 128 Hz cosine of
    amplitude 0.5. The cosine is not a harmonic of that sawtooth. There is
    no added noise. ``seq_length`` sets both the length and the sampling
    rate in hertz.

    Returns
    -------
    t
        Time in seconds, shape ``(N,)``.
    signal
        Observed mixture, shape ``(N,)``.
    components
        Shape ``(2, N)``. Row 0 is the sawtooth and row 1 is the cosine.
    noise
        Zeros, shape ``(N,)``.

    ``signal`` equals ``components.sum(axis=0) + noise``.
    """

    saw_hz = float(saw_frequency)
    cosine_hz = float(cosine_frequency)
    saw_scale = float(saw_amplitude)
    cosine_scale = float(cosine_amplitude)
    if not all(np.isfinite(value) for value in (saw_scale, cosine_scale)):
        raise ValueError("each amplitude must be a finite number")
    time = _time_grid(seq_length)
    nyquist = 0.5 * float(seq_length)
    if saw_hz <= 0.0 or saw_hz >= nyquist or cosine_hz <= 0.0 or cosine_hz >= nyquist:
        raise ValueError("each frequency must lie strictly inside (0, seq_length / 2)")
    sawtooth = saw_scale * (2.0 * np.mod(saw_hz * time, 1.0) - 1.0)
    cosine = cosine_scale * np.cos(2.0 * np.pi * cosine_hz * time)
    components = np.stack([sawtooth, cosine], axis=0)
    noise = np.zeros_like(time)
    signal = components.sum(axis=0)
    return time, signal, components, noise
