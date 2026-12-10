"""Trend tests and one-pass removal before a decomposition."""

from __future__ import annotations

import numpy as np
from scipy.stats import binomtest, norm

_MEMD_MIN_CHANNELS = 3
_MEMD_MAX_CHANNELS = 16


def moving_average_trend(
    signal: np.ndarray, window: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Remove a slow trend with a wide moving average along time.

    The last axis is time. A univariate series ``[T]``, one record ``[C, T]``,
    and a batch ``[N, C, T]`` are all accepted. The two returned arrays sum
    to the input.

    Arguments
    ----------
    signal
        Real series whose last axis is time.
    window
        Odd kernel width. ``None`` uses about one eighth of the length.

    Returns
    -------
        The periodic part and the trend, both with the input shape.
    """

    values = np.asarray(signal, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("signal contains a non-finite value")
    if values.ndim == 0 or values.shape[-1] < 4:
        raise ValueError(
            "moving-average detrending needs a time axis of length at least 4"
        )
    width = _odd_window(int(values.shape[-1]), window)
    kernel = np.full(width, 1.0 / float(width), dtype=np.float64)
    pad = width // 2
    padded = np.pad(values, [(0, 0)] * (values.ndim - 1) + [(pad, pad)], mode="reflect")
    trend = np.apply_along_axis(
        lambda row: np.convolve(row, kernel, mode="valid"), -1, padded
    )
    return values - trend, trend


def emd_trend(signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remove the EMD or MEMD residue from one record.

    ``[T]`` and ``[1, T]`` use one EMD call. ``[C, T]`` with three to sixteen
    channels uses MEMD. Two channels, or more than sixteen, are handled by
    one EMD call per channel because MEMD rejects those widths. A batch
    ``[N, C, T]`` is rejected.

    Arguments
    ----------
    signal
        One record. The last axis is time.

    Returns
    -------
        The sum of the oscillatory modes and the residue. They add up to
        the input and keep its shape.
    """

    values = np.asarray(signal, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("signal contains a non-finite value")
    if values.ndim == 1:
        periodic, trend = _emd_channel(values)
        return periodic, trend
    if values.ndim != 2:
        raise ValueError(
            "emd detrending accepts one record of shape [T], [1, T], or [C, T]"
        )
    channels, _length = values.shape
    if channels == 1:
        periodic, trend = _emd_channel(values[0])
        return periodic.reshape(1, -1), trend.reshape(1, -1)
    if _MEMD_MIN_CHANNELS <= channels <= _MEMD_MAX_CHANNELS:
        return _memd_record(values)
    periodic = np.empty_like(values)
    trend = np.empty_like(values)
    for index, channel in enumerate(values):
        periodic[index], trend[index] = _emd_channel(channel)
    return periodic, trend


def separate_trend(
    signal: np.ndarray,
    method: str = "moving_average",
    window: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Dispatch to a moving average or to EMD."""

    name = str(method)
    if name == "moving_average":
        return moving_average_trend(signal, window=window)
    if name == "emd":
        return emd_trend(signal)
    raise ValueError("method must be 'moving_average' or 'emd'")


def mann_kendall_test(signal: np.ndarray) -> bool | list[bool]:
    """Test each channel for a monotonic trend with the Mann-Kendall statistic.

    A univariate series ``[T]`` or ``[1, T]`` returns one boolean. A
    multivariate series ``[C, T]`` returns one boolean per channel. The
    two-sided significance level is 0.05. Ties reduce the variance.
    """

    values = np.asarray(signal, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("signal contains a non-finite value")
    if values.ndim == 1:
        rows = values.reshape(1, -1)
        one_channel = True
    elif values.ndim == 2:
        rows = values
        one_channel = int(values.shape[0]) == 1
    else:
        raise ValueError("signal must have shape [T] or [C, T]")
    decisions = []
    for row in rows:
        series = np.asarray(row, dtype=np.float64).reshape(-1)
        count = int(series.size)
        if count < 3:
            decisions.append(False)
            continue
        statistic = 0.0
        for index in range(count - 1):
            statistic += float(np.sign(series[index + 1 :] - series[index]).sum())
        _, ties = np.unique(series, return_counts=True)
        repeated = ties[ties > 1]
        variance = (
            count * (count - 1) * (2 * count + 5)
            - float(np.sum(repeated * (repeated - 1) * (2 * repeated + 5)))
        ) / 18.0
        if variance <= 0.0:
            decisions.append(False)
            continue
        if statistic > 0.0:
            score = (statistic - 1.0) / np.sqrt(variance)
        elif statistic < 0.0:
            score = (statistic + 1.0) / np.sqrt(variance)
        else:
            score = 0.0
        decisions.append(float(2.0 * norm.sf(abs(score))) < 0.05)
    if one_channel:
        return decisions[0]
    return decisions


def sen_slopeestimate(signal: np.ndarray) -> float | list[float]:
    """Estimate the slope of each channel by the median pairwise slope.

    A univariate series returns one float. A multivariate series returns one
    float per channel. The slope is in amplitude per sample.
    """

    values = np.asarray(signal, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("signal contains a non-finite value")
    if values.ndim == 1:
        rows = values.reshape(1, -1)
        one_channel = True
    elif values.ndim == 2:
        rows = values
        one_channel = int(values.shape[0]) == 1
    else:
        raise ValueError("signal must have shape [T] or [C, T]")
    slopes = []
    for row in rows:
        series = np.asarray(row, dtype=np.float64).reshape(-1)
        count = int(series.size)
        if count < 2:
            slopes.append(0.0)
            continue
        pairwise = [
            (series[index + 1 :] - series[index])
            / np.arange(1, count - index, dtype=np.float64)
            for index in range(count - 1)
        ]
        slopes.append(float(np.median(np.concatenate(pairwise))))
    if one_channel:
        return slopes[0]
    return slopes


def cox_stuart_test(signal: np.ndarray) -> bool | list[bool]:
    """Test each channel by comparing its first half with its second half.

    A univariate series returns one boolean. A multivariate series returns
    one boolean per channel. Zero differences are ignored, and the remaining
    signs are tested against a fair coin at level 0.05.
    """

    values = np.asarray(signal, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("signal contains a non-finite value")
    if values.ndim == 1:
        rows = values.reshape(1, -1)
        one_channel = True
    elif values.ndim == 2:
        rows = values
        one_channel = int(values.shape[0]) == 1
    else:
        raise ValueError("signal must have shape [T] or [C, T]")
    decisions = []
    for row in rows:
        series = np.asarray(row, dtype=np.float64).reshape(-1)
        count = int(series.size)
        if count < 4:
            decisions.append(False)
            continue
        half = count // 2
        if count % 2:
            left, right = series[:half], series[half + 1 :]
        else:
            left, right = series[:half], series[half:]
        difference = right[: left.size] - left
        positive = int(np.sum(difference > 0.0))
        negative = int(np.sum(difference < 0.0))
        trials = positive + negative
        if trials == 0:
            decisions.append(False)
            continue
        decisions.append(float(binomtest(positive, trials, 0.5).pvalue) < 0.05)
    if one_channel:
        return decisions[0]
    return decisions


def seasonal_kendall_test(signal: np.ndarray) -> bool | list[bool]:
    """Test each channel for a trend inside its repeating season.

    The season length is the first autocorrelation peak of at least 0.3.
    Each phase of that season gets its own Mann-Kendall statistic, and the
    statistics are added. A series without such a peak is tested as one
    sequence. The decision also requires Sen's slope to be visible against
    the series scale. A univariate series returns one boolean. A multivariate
    series returns one boolean per channel.
    """

    values = np.asarray(signal, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("signal contains a non-finite value")
    if values.ndim == 1:
        rows = values.reshape(1, -1)
        one_channel = True
    elif values.ndim == 2:
        rows = values
        one_channel = int(values.shape[0]) == 1
    else:
        raise ValueError("signal must have shape [T] or [C, T]")
    decisions = []
    for row in rows:
        series = np.asarray(row, dtype=np.float64).reshape(-1)
        centered = series - float(series.mean())
        period = None
        if centered.size >= 8 and float(np.dot(centered, centered)) > 1e-12:
            correlation = np.correlate(centered, centered, mode="full")
            correlation = correlation[centered.size - 1 :]
            correlation = correlation / correlation[0]
            limit = centered.size // 2
            peaks = [
                lag
                for lag in range(2, max(limit - 1, 2))
                if correlation[lag] >= correlation[lag - 1]
                and correlation[lag] > correlation[lag + 1]
                and correlation[lag] >= 0.3
            ]
            if peaks:
                period = int(peaks[0])
        if period is None:
            samples = [series]
        else:
            samples = [series[season::period] for season in range(period)]
        statistic = 0.0
        variance = 0.0
        for sample in samples:
            count = int(sample.size)
            if count < 3:
                continue
            part = 0.0
            for index in range(count - 1):
                part += float(np.sign(sample[index + 1 :] - sample[index]).sum())
            _, ties = np.unique(sample, return_counts=True)
            repeated = ties[ties > 1]
            part_var = (
                count * (count - 1) * (2 * count + 5)
                - float(np.sum(repeated * (repeated - 1) * (2 * repeated + 5)))
            ) / 18.0
            statistic += part
            variance += float(part_var)
        if variance <= 0.0:
            decisions.append(False)
            continue
        if statistic > 0.0:
            score = (statistic - 1.0) / np.sqrt(variance)
        elif statistic < 0.0:
            score = (statistic + 1.0) / np.sqrt(variance)
        else:
            score = 0.0
        count = int(series.size)
        pairwise = [
            (series[index + 1 :] - series[index])
            / np.arange(1, count - index, dtype=np.float64)
            for index in range(count - 1)
        ]
        slope = float(np.median(np.concatenate(pairwise))) if count >= 2 else 0.0
        visible = abs(slope) * float(count) > 0.05 * (float(np.std(series)) + 1e-12)
        decisions.append(float(2.0 * norm.sf(abs(score))) < 0.05 and visible)
    if one_channel:
        return decisions[0]
    return decisions


def seasonal_trend_decomposition_trend_test(signal: np.ndarray) -> bool | list[bool]:
    """
    Remove the seasonal cycle with STL, then test the remaining trend.

    The period is the first autocorrelation peak of at least 0.3, and the
    seasonal window is an odd integer of at least 7 when the period allows it.
    Mann-Kendall is applied to the STL trend. The result is kept when Sen's
    slope of that trend is visible against the original series. A series
    without a usable period is tested directly. A univariate series returns
    one boolean. A multivariate series returns one boolean per channel.
    """

    from pysdkit import STL

    values = np.asarray(signal, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("signal contains a non-finite value")
    if values.ndim == 1:
        rows = values.reshape(1, -1)
        one_channel = True
    elif values.ndim == 2:
        rows = values
        one_channel = int(values.shape[0]) == 1
    else:
        raise ValueError("signal must have shape [T] or [C, T]")
    decisions = []
    for row in rows:
        series = np.asarray(row, dtype=np.float64).reshape(-1)
        centered = series - float(series.mean())
        period = None
        if centered.size >= 8 and float(np.dot(centered, centered)) > 1e-12:
            correlation = np.correlate(centered, centered, mode="full")
            correlation = correlation[centered.size - 1 :]
            correlation = correlation / correlation[0]
            limit = centered.size // 2
            peaks = [
                lag
                for lag in range(2, max(limit - 1, 2))
                if correlation[lag] >= correlation[lag - 1]
                and correlation[lag] > correlation[lag + 1]
                and correlation[lag] >= 0.3
            ]
            if peaks:
                period = int(peaks[0])
        examined = series
        if period is not None and 2 <= period and period * 2 < series.size:
            seasonal = 7 if period >= 7 else period
            if seasonal % 2 == 0:
                seasonal += 1
            seasonal = max(int(seasonal), 3)
            examined = np.asarray(
                STL(period=int(period), seasonal=int(seasonal), robust=True)
                .fit_transform(series)
                .trend,
                dtype=np.float64,
            ).reshape(-1)
        count = int(examined.size)
        if count < 3:
            decisions.append(False)
            continue
        statistic = 0.0
        for index in range(count - 1):
            statistic += float(np.sign(examined[index + 1 :] - examined[index]).sum())
        _, ties = np.unique(examined, return_counts=True)
        repeated = ties[ties > 1]
        variance = (
            count * (count - 1) * (2 * count + 5)
            - float(np.sum(repeated * (repeated - 1) * (2 * repeated + 5)))
        ) / 18.0
        if variance <= 0.0:
            decisions.append(False)
            continue
        if statistic > 0.0:
            score = (statistic - 1.0) / np.sqrt(variance)
        elif statistic < 0.0:
            score = (statistic + 1.0) / np.sqrt(variance)
        else:
            score = 0.0
        pairwise = [
            (examined[index + 1 :] - examined[index])
            / np.arange(1, count - index, dtype=np.float64)
            for index in range(count - 1)
        ]
        slope = float(np.median(np.concatenate(pairwise)))
        visible = abs(slope) * float(series.size) > 0.05 * (
            float(np.std(series)) + 1e-12
        )
        decisions.append(float(2.0 * norm.sf(abs(score))) < 0.05 and visible)
    if one_channel:
        return decisions[0]
    return decisions


def _odd_window(length: int, window: int | None) -> int:
    if window is None:
        window = max(31, int(length) // 8)
    width = int(window)
    if width < 3:
        raise ValueError("window must be at least 3")
    if width % 2 == 0:
        width += 1
    if width >= int(length):
        width = int(length) - 1
        if width % 2 == 0:
            width -= 1
    if width < 3:
        raise ValueError("signal is too short for a moving-average trend")
    return width


def _emd_channel(channel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from pysdkit import EMD

    wave = np.asarray(channel, dtype=np.float64).reshape(-1)
    model = EMD()
    model.fit_transform(wave)
    trend = np.asarray(model.residue, dtype=np.float64).reshape(-1)
    if trend.shape != wave.shape:
        raise RuntimeError("EMD residue does not match the channel length")
    return wave - trend, trend


def _memd_record(channels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from pysdkit import MEMD

    record = np.asarray(channels, dtype=np.float64)
    imfs = np.asarray(
        MEMD(n_dir=8, max_iter=80).fit_transform(record), dtype=np.float64
    )
    trend = np.swapaxes(imfs[-1], 0, 1)
    if trend.shape != record.shape:
        raise RuntimeError("MEMD residue does not match the record shape")
    return record - trend, trend
