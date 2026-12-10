"""Figures for shared masks, spectra, and decomposed waveforms."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


def plot_shared_masks(
    true_masks: np.ndarray,
    predicted_masks: np.ndarray,
    mask_valid: np.ndarray,
    *,
    true_waveforms: np.ndarray,
    predicted_waveforms: np.ndarray,
    sampling_rate: float | None,
    length: int,
    title: str,
    channel: int = 0,
) -> plt.Figure:
    """
    Draw one channel: seven modes as true waveform, predicted waveform, true mask, and predicted mask.

    The Wiener gain is shared, so the mask columns are the same on every
    channel page. Waveform columns show only ``channel``. Unreliable
    frequency bins are omitted so a placeholder assignment is not drawn as a
    real noise mask. Mask axes stay on ``[0, 1]``.

    Arguments
    ----------
    true_masks
        Oracle masks. Shape ``[7, F]``.
    predicted_masks
        Model masks. Shape ``[7, F]``.
    mask_valid
        True where the oracle bin is a reliable label. Shape ``[F]``.
    true_waveforms
        Stored components. Shape ``[7, C, N]``.
    predicted_waveforms
        Reconstructed components. Shape ``[7, C, N]``.
    sampling_rate
        Hertz when known and positive. Otherwise frequency is ``i / N``.
    length
        True number of time samples.
    title
        Figure title. The caller includes the split, step, and record size.
    channel
        Channel drawn in the waveform columns. The first channel is 0.

    Returns
    -------
        The Matplotlib figure. The caller closes it after saving.
    """

    truth = np.asarray(true_masks, dtype=np.float64)
    predicted = np.asarray(predicted_masks, dtype=np.float64)
    valid = np.asarray(mask_valid, dtype=bool)
    true_time = np.asarray(true_waveforms, dtype=np.float64)
    pred_time = np.asarray(predicted_waveforms, dtype=np.float64)
    if true_time.ndim != 3 or pred_time.ndim != 3:
        raise ValueError("waveforms must have shape [7, C, N]")
    if true_time.shape[1] != pred_time.shape[1]:
        raise ValueError(
            "true and predicted waveforms must have the same channel count"
        )
    channel_count = int(true_time.shape[1])
    channel_index = int(channel)
    if channel_index < 0 or channel_index >= channel_count:
        raise ValueError(f"channel {channel_index} is outside 0..{channel_count - 1}")
    bins = int(valid.shape[0])
    samples = int(length)
    truth = truth[:, :bins]
    predicted = predicted[:, :bins]
    true_time = true_time[:, channel_index, :samples]
    pred_time = pred_time[:, channel_index, :samples]
    frequency_index = np.arange(bins)
    time_index = np.arange(samples)
    if sampling_rate is not None and float(sampling_rate) > 0.0:
        frequency_axis = frequency_index * float(sampling_rate) / float(length)
        time_axis = time_index / float(sampling_rate)
        frequency_label = "频率 (Hz)"
        time_label = "时间 (s)"
    else:
        frequency_axis = frequency_index / float(max(length, 1))
        time_axis = time_index
        frequency_label = "归一化频率 (i/N)"
        time_label = "采样点"
    colors = [
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#8c564b",
        "#7f7f7f",
    ]
    font_file = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    if Path(font_file).is_file():
        from matplotlib import font_manager

        font_manager.fontManager.addfont(font_file)
        plt.rcParams["font.family"] = "Noto Sans CJK JP"
        plt.rcParams["axes.unicode_minus"] = False
    figure, axes = plt.subplots(
        7, 4, figsize=(16, 14), sharex="col", constrained_layout=True
    )
    headings = ("真实波形", "预测波形", "真实掩码", "预测掩码")
    for slot in range(7):
        axes[slot, 0].plot(
            time_axis, true_time[slot], color=colors[slot], linewidth=1.2
        )
        axes[slot, 1].plot(
            time_axis, pred_time[slot], color=colors[slot], linewidth=1.2
        )
        span = max(
            float(np.max(np.abs(true_time[slot]))),
            float(np.max(np.abs(pred_time[slot]))),
            1e-6,
        )
        axes[slot, 0].set_ylim(-1.1 * span, 1.1 * span)
        axes[slot, 1].set_ylim(-1.1 * span, 1.1 * span)
        for column, values in ((2, truth[slot]), (3, predicted[slot])):
            shown = values.astype(np.float64).copy()
            shown[~valid] = np.nan
            axes[slot, column].plot(
                frequency_axis, shown, color=colors[slot], linewidth=1.2
            )
            axes[slot, column].set_ylim(0.0, 1.0)
        axes[slot, 0].set_ylabel("噪声" if slot == 6 else f"模态 {slot}")
        for column in range(4):
            _style_panel(axes[slot, column])
    for column, heading in enumerate(headings):
        axes[0, column].set_title(heading)
    for column in (0, 1):
        axes[-1, column].set_xlabel(time_label)
    for column in (2, 3):
        axes[-1, column].set_xlabel(frequency_label)
    heading = title
    if channel_count > 1:
        heading = f"{title}  通道 {channel_index + 1}/{channel_count}"
    figure.suptitle(heading + "\n掩码间断处是没有可靠标签的频点")
    return figure


def save_shared_mask_pdf(
    path: str | Path,
    true_masks: np.ndarray,
    predicted_masks: np.ndarray,
    mask_valid: np.ndarray,
    *,
    true_waveforms: np.ndarray,
    predicted_waveforms: np.ndarray,
    sampling_rate: float | None,
    length: int,
    title: str,
) -> None:
    """
    Save one PDF page per channel.

    Arguments
    ----------
    path
        Destination ``.pdf``. Parent directories must already exist.
    true_masks, predicted_masks, mask_valid, true_waveforms, predicted_waveforms, sampling_rate, length, title
        Passed through to :func:`plot_shared_masks`. Waveforms have shape
        ``[7, C, N]``. A one-channel record is a one-page PDF.

    Returns
    -------
        None. Each page is one channel, in channel order.
    """

    channel_count = int(np.asarray(true_waveforms).shape[1])
    with PdfPages(path) as pdf:
        for channel in range(channel_count):
            figure = plot_shared_masks(
                true_masks,
                predicted_masks,
                mask_valid,
                true_waveforms=true_waveforms,
                predicted_waveforms=predicted_waveforms,
                sampling_rate=sampling_rate,
                length=length,
                title=title,
                channel=channel,
            )
            try:
                pdf.savefig(figure)
            finally:
                plt.close(figure)


def _style_panel(axis) -> None:
    axis.set_axisbelow(True)
    axis.set_facecolor("#f4f6f8")
    axis.grid(True, linestyle="--", linewidth=0.6, color="#9aa0a6", alpha=0.85)
    for spine in axis.spines.values():
        spine.set_color("#6b7280")
        spine.set_linewidth(0.7)


def _as_numpy(values: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
    """
    Copy a tensor or array onto the CPU as a NumPy array.

    Arguments
    ----------
    values
        A NumPy array or a PyTorch tensor. A tensor is detached before it is copied.

    Returns
    -------
        A NumPy array. The original tensor is not modified.
    """
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()
    return np.asarray(values)


def _as_channels(signal: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
    """
    Turn a univariate or multivariate signal into a two-dimensional array.

    Arguments
    ----------
    signal
        A univariate series of shape ``[N]`` or a multivariate series of shape
        ``[C, N]``. A PyTorch tensor is accepted and moved to NumPy first.

    Returns
    -------
        An array of shape ``[C, N]``. A one-dimensional input becomes one channel.

    Raises
    ------
    ValueError
        The input is not one- or two-dimensional.
    """

    array = _as_numpy(signal)
    if array.ndim == 1:
        array = array[None, :]
    if array.ndim != 2:
        raise ValueError(f"signal must have shape [N] or [C, N], got {array.shape}")
    return array


def _style_axis(axis, grid: bool, label_fontsize: int, ylabel: str) -> None:
    """
    Apply the shared axis label, grid, and tick size.

    Arguments
    ----------
    axis
        The Matplotlib axis to update.
    grid
        Draw a light grid when true.
    label_fontsize
        Font size of the y-axis label. Tick labels are three points smaller.
    ylabel
        Text of the y-axis label. An empty string leaves the label blank.

    Returns
    -------
        None
    """
    axis.set_ylabel(ylabel, fontsize=label_fontsize)
    axis.grid(grid, alpha=0.3)
    axis.tick_params(labelsize=max(label_fontsize - 3, 8))


def plot_signal(
    signal: Union[np.ndarray, torch.Tensor],
    color: str = "royalblue",
    figsize: Tuple[int, int] = (8, 3),
    title: str = None,
    xlabel: str = "Time",
    ylabel: str = "Amplitude",
    grid: bool = True,
    sharex: bool = True,
    title_fontsize: int = 15,
    label_fontsize: int = 14,
) -> plt.Figure:
    """
    Plot one univariate or multivariate signal.

    A multivariate signal uses one row per channel. ``figsize`` is the size of
    a single row, and the figure height is that height times the channel count.

    Arguments
    ----------
    signal
        A series of shape ``[N]`` or ``[C, N]``. A tensor is accepted.
    color
        Line color used for every channel.
    figsize
        Width and height, in inches, of one channel row.
    title
        Figure title. Omitted when ``None``.
    xlabel
        Label of the shared time axis.
    ylabel
        Label of each amplitude axis. Extra channels append the channel index.
    grid
        Draw a grid on every row when true.
    sharex
        Share the time axis across channel rows when true.
    title_fontsize
        Font size of the figure title.
    label_fontsize
        Font size of the axis labels.

    Returns
    -------
        The Matplotlib figure. The caller owns it and should close it.
    """

    channels = _as_channels(signal)
    count, length = channels.shape
    figure, axes = plt.subplots(
        count,
        1,
        figsize=(figsize[0], figsize[1] * count),
        sharex=sharex,
        squeeze=False,
        constrained_layout=True,
    )
    time = np.arange(length)
    for index, axis in enumerate(axes[:, 0]):
        axis.plot(time, channels[index], color=color, linewidth=0.9)
        label = ylabel if count == 1 else f"{ylabel}\nch {index}"
        _style_axis(axis, grid, label_fontsize, label)
    axes[-1, 0].set_xlabel(xlabel, fontsize=label_fontsize)
    if title:
        figure.suptitle(title, fontsize=title_fontsize)
    return figure


def plot_spectrum(
    signal: Union[np.ndarray, torch.Tensor],
    color: str = "royalblue",
    figsize: Tuple[int, int] = (8, 3),
    title: str = None,
    xlabel: str = "Frequency",
    ylabel: str = "Amplitude",
    grid: bool = True,
    sharex: bool = True,
    title_fontsize: int = 15,
    label_fontsize: int = 14,
    sampling_rate: Optional[float] = None,
    vlines: Optional[Sequence[Mapping[str, Any]]] = None,
) -> plt.Figure:
    """
    Plot the absolute real FFT of a signal.

    The row layout matches ``plot_signal``: one channel per row, and the figure
    height grows with the channel count.

    Arguments
    ----------
    signal
        Time-domain series of shape ``[N]`` or ``[C, N]``. The spectrum is
        ``abs(rfft(signal))`` along the last axis.
    color
        Line color of every spectrum.
    figsize
        Width and height, in inches, of one channel row.
    title
        Figure title. Omitted when ``None``.
    xlabel
        Label of the shared frequency axis.
    ylabel
        Label of each amplitude axis. Extra channels append the channel index.
    grid
        Draw a grid on every row when true.
    sharex
        Share the frequency axis across channel rows when true.
    title_fontsize
        Font size of the figure title.
    label_fontsize
        Font size of the axis labels.
    sampling_rate
        Samples per second. When set, the horizontal axis is in hertz.
        When ``None``, the axis is the frequency-bin index.
    vlines
        Vertical markers drawn on every channel, typically cut positions.
        Each mapping may contain ``x`` (positions), ``color``, ``linestyle``,
        and ``label``. An empty ``x`` is skipped. Labels appear on the first
        row only.

    Returns
    -------
        The Matplotlib figure. The caller owns it and should close it.
    """

    channels = _as_channels(signal)
    count, length = channels.shape
    spectrum = np.abs(np.fft.rfft(channels, axis=-1))
    if sampling_rate is None:
        frequency = np.arange(spectrum.shape[-1])
    else:
        frequency = np.fft.rfftfreq(length, d=1.0 / float(sampling_rate))
    figure, axes = plt.subplots(
        count,
        1,
        figsize=(figsize[0], figsize[1] * count),
        sharex=sharex,
        squeeze=False,
        constrained_layout=True,
    )
    labeled = set()
    for index, axis in enumerate(axes[:, 0]):
        axis.plot(frequency, spectrum[index], color=color, linewidth=0.9)
        for line in vlines or ():
            positions = np.asarray(line.get("x", []), dtype=float).reshape(-1)
            if positions.size == 0:
                continue
            name = line.get("label")
            use_label = name if index == 0 and name not in labeled else None
            if use_label:
                labeled.add(name)
            axis.vlines(
                positions,
                0.0,
                1.0,
                transform=axis.get_xaxis_transform(),
                colors=line.get("color", "black"),
                linestyles=line.get("linestyle", "--"),
                linewidth=1.0,
                label=use_label,
            )
        label = ylabel if count == 1 else f"{ylabel}\nch {index}"
        _style_axis(axis, grid, label_fontsize, label)
        if index == 0 and labeled:
            axis.legend(fontsize=max(label_fontsize - 4, 8))
    axes[-1, 0].set_xlabel(xlabel, fontsize=label_fontsize)
    if title:
        figure.suptitle(title, fontsize=title_fontsize)
    return figure


def plot_decomposition(
    signal: Union[np.ndarray, torch.Tensor],
    imfs: Union[np.ndarray, torch.Tensor],
    figsize: Tuple[int, int] = (8, 2),
    title: str = None,
    xlabel: str = "Time",
    ylabel: str = "Amplitude",
    grid: bool = True,
    sharex: bool = True,
    title_fontsize: int = 15,
    label_fontsize: int = 14,
) -> plt.Figure:
    """
    Plot a raw signal and the modes it decomposes into.

    The first row is the raw signal and each following row is one mode.
    A multivariate signal uses one column per channel. ``figsize`` is the
    size of one panel. The width grows with the channel count and the height
    grows with the number of rows.

    Arguments
    ----------
    signal
        Observed series of shape ``[N]`` or ``[C, N]``.
    imfs
        Intrinsic mode functions. Shape ``[K, N]`` for one channel, or
        ``[C, K, N]`` when ``signal`` has ``C`` channels. ``K`` may be zero.
    figsize
        Width and height, in inches, of one panel. Several channels widen the
        figure beyond this width when ``2.4 * C`` is larger.
    title
        Figure title. Omitted when ``None``.
    xlabel
        Label of the time axis on the bottom row.
    ylabel
        Unused for the row names. The first row is labeled ``Signal`` and
        later rows are labeled ``IMF 1``, ``IMF 2``, and so on, on the first
        column only.
    grid
        Draw a grid on every panel when true.
    sharex
        Share the time axis down each column when true.
    title_fontsize
        Font size of the figure title and of the per-channel titles.
    label_fontsize
        Font size of the axis labels.

    Returns
    -------
        The Matplotlib figure. The caller owns it and should close it.

    Raises
    ------
    ValueError
        ``imfs`` does not match the channel count or the time length of ``signal``.
    """

    observed = _as_channels(signal)
    channels, length = observed.shape
    modes = _as_numpy(imfs)
    if modes.ndim == 2:
        if channels != 1:
            raise ValueError("multivariate signal needs imfs shaped [C, K, N]")
        modes = modes[None, ...]
    if modes.ndim != 3 or modes.shape[0] != channels or modes.shape[-1] != length:
        raise ValueError(
            f"imfs must be [K, N] or [C, K, N] matching signal {observed.shape}, "
            f"got {modes.shape}"
        )
    mode_count = int(modes.shape[1])
    rows = 1 + mode_count
    width = figsize[0] if channels == 1 else max(figsize[0], 2.4 * channels)
    figure, axes = plt.subplots(
        rows,
        channels,
        figsize=(width, figsize[1] * rows),
        sharex=sharex,
        squeeze=False,
        constrained_layout=True,
    )
    time = np.arange(length)
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for column in range(channels):
        axes[0, column].plot(time, observed[column], color="black", linewidth=0.9)
        if channels > 1:
            axes[0, column].set_title(f"Channel {column}", fontsize=title_fontsize - 2)
        _style_axis(
            axes[0, column], grid, label_fontsize, "Signal" if column == 0 else ""
        )
        for mode in range(mode_count):
            axis = axes[mode + 1, column]
            axis.plot(
                time,
                modes[column, mode],
                color=palette[mode % len(palette)],
                linewidth=0.9,
            )
            _style_axis(
                axis,
                grid,
                label_fontsize,
                f"IMF {mode + 1}" if column == 0 else "",
            )
        axes[-1, column].set_xlabel(xlabel, fontsize=label_fontsize)
    if title:
        figure.suptitle(title, fontsize=title_fontsize)
    return figure


def _finite_cuts(
    values: Optional[Sequence[float]], frequency: np.ndarray
) -> np.ndarray:
    """Keep finite cut locations that sit strictly inside the frequency axis."""

    cuts = np.asarray([] if values is None else values, dtype=float)
    cuts = cuts[np.isfinite(cuts)]
    return np.unique(cuts[(cuts > frequency[0]) & (cuts < frequency[-1])])


def _label_rows(labels: np.ndarray, channels: int, bins: int) -> np.ndarray:
    """Broadcast class labels to ``[channels, bins]``."""

    values = np.asarray(labels)
    if values.ndim == 1:
        values = np.broadcast_to(values, (channels, values.shape[0]))
    values = np.asarray(values)
    if values.ndim != 2 or values.shape[0] != channels:
        raise ValueError(
            f"labels must be [F] or [C, F] with C={channels}, got {values.shape}"
        )
    return values[:, :bins]


def _fill_class_bands(
    axis,
    labels: np.ndarray,
    frequency: np.ndarray,
    palette: Sequence,
    origin: int,
) -> None:
    """Shade each run of equal class ids. Class ``origin`` uses the first color."""

    bins = int(min(labels.shape[0], frequency.shape[0]))
    if bins == 0:
        return
    edges = np.empty((bins + 1,), dtype=float)
    edges[0] = frequency[0]
    edges[-1] = frequency[bins - 1]
    if bins > 1:
        edges[1:-1] = 0.5 * (frequency[: bins - 1] + frequency[1:bins])
    start = 0
    for index in range(1, bins + 1):
        if index < bins and int(labels[index]) == int(labels[start]):
            continue
        class_id = int(labels[start])
        color = palette[(int(origin) - class_id) % len(palette)]
        axis.axvspan(
            edges[start],
            edges[index],
            color=color,
            alpha=0.35,
            linewidth=0,
            zorder=0,
        )
        start = index


def plot_observation(
    signal: Union[np.ndarray, torch.Tensor],
    imfs: Union[np.ndarray, torch.Tensor],
    sampling_rate: Optional[float] = None,
    cut_frequencies: Optional[Sequence[float]] = None,
    predicted_cut_frequencies: Optional[Sequence[float]] = None,
    mode_labels: Optional[Union[np.ndarray, torch.Tensor]] = None,
    predicted_labels: Optional[Union[np.ndarray, torch.Tensor]] = None,
    fft_length: Optional[int] = None,
    figsize: Tuple[int, int] = (8, 1.6),
    title: str = None,
    grid: bool = True,
    title_fontsize: int = 15,
    label_fontsize: int = 14,
    max_width: Optional[float] = None,
) -> plt.Figure:
    """
    Plot the raw signal, its true modes, and the frequency partition.

    Each channel is one column. The upper rows are the time-domain signal
    and one row per true mode. The next row is the spectrum with the true
    class of each frequency bin filled behind it. ``predicted_labels`` adds
    the same spectrum again, filled by the model's class prediction, so the
    two frequency rows can be compared. The lowest-frequency class uses the
    same color as the first true mode.

    Arguments
    ----------
    signal
        Observed series of shape ``[N]`` or ``[C, N]``.
    imfs
        Modes of shape ``[K, N]`` for one channel, or ``[C, K, N]``. ``K``
        may be zero.
    sampling_rate
        Samples per second. When set, the spectrum axis and ``cut_frequencies``
        are in hertz. When ``None``, both use frequency-bin indices.
    cut_frequencies
        Shared true cut locations for every channel, in the same units as the
        spectrum axis. ``None`` or an empty sequence draws the spectrum
        without a partition. These cuts shade the bands.
    predicted_cut_frequencies
        Predicted cut locations drawn as solid lines on the spectrum. They
        do not change the shaded bands. ``None`` draws no predicted cuts.
        Ignored when ``mode_labels`` is set, because the class fill replaces
        the cut marks.
    mode_labels
        True class of each frequency bin, shape ``[F]`` or ``[C, F]``. Class 0
        is the highest frequency. ``None`` leaves the true spectrum without a
        class fill.
    predicted_labels
        Predicted class of each frequency bin, same shapes as ``mode_labels``.
        Adds one spectrum row under the true partition.
    fft_length
        FFT length used for the spectrum rows. ``None`` uses the signal length.
        Labels are aligned to this frequency grid.
    figsize
        Width and height, in inches, of one panel. The figure width is this
        width times the channel count. The figure height is this height times
        the number of rows: one signal row, one row per true mode, one true
        spectrum row, and one predicted spectrum row when ``predicted_labels``
        is set.
    max_width
        Accepted so older callers still run. It no longer changes the figure
        size, because capping the page made columns narrower than their labels.
    title
        Figure title. Omitted when ``None``.
    grid
        Draw a light grid on every panel when true.
    title_fontsize
        Font size of the figure title and of the per-channel titles.
    label_fontsize
        Font size of the axis labels.

    Returns
    -------
        The Matplotlib figure. The caller owns it and should close it.

    Raises
    ------
    ValueError
        ``imfs`` does not match the channel count or the time length of
        ``signal``, or a label array does not have one row per channel.
    """

    observed = _as_channels(signal)
    channels, length = observed.shape
    modes = _as_numpy(imfs)
    if modes.ndim == 2:
        if channels != 1:
            raise ValueError("multivariate signal needs imfs shaped [C, K, N]")
        modes = modes[None, ...]
    if modes.ndim != 3 or modes.shape[0] != channels or modes.shape[-1] != length:
        raise ValueError(
            f"imfs must be [K, N] or [C, K, N] matching signal {observed.shape}, "
            f"got {modes.shape}"
        )
    mode_count = int(modes.shape[1])
    compare = predicted_labels is not None
    rows = mode_count + 2 + int(compare)
    spectrum_row = mode_count + 1
    panel_width = float(figsize[0])
    panel_height = float(figsize[1])
    # One full panel per channel and per row. ``max_width`` is not applied:
    # a tighter page leaves the axis labels wider than a column, and
    # constrained layout then gives up.
    del max_width
    width = panel_width * channels
    height = panel_height * rows
    figure = plt.figure(
        figsize=(width, height),
        constrained_layout=True,
    )
    grid_spec = figure.add_gridspec(rows, channels)
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    time = np.arange(length)
    n_fft = int(length if fft_length is None else fft_length)
    spectrum = np.abs(np.fft.rfft(observed, n=n_fft, axis=-1))
    if sampling_rate is None:
        frequency = np.arange(spectrum.shape[-1], dtype=float)
        frequency_label = "Frequency bin"
    else:
        frequency = np.fft.rfftfreq(n_fft, d=1.0 / float(sampling_rate))
        frequency_label = "Frequency (Hz)"
    bins = int(frequency.shape[0])
    true_labels = (
        None
        if mode_labels is None
        else _label_rows(np.asarray(mode_labels), channels, bins)
    )
    forecast = (
        None
        if predicted_labels is None
        else _label_rows(np.asarray(predicted_labels), channels, bins)
    )
    if true_labels is not None:
        origin = int(true_labels.max()) if true_labels.size else 0
    elif forecast is not None:
        origin = int(forecast.max()) if forecast.size else 0
    else:
        origin = 0
    use_cuts = true_labels is None
    cuts = _finite_cuts(cut_frequencies, frequency) if use_cuts else np.asarray([])
    predicted = (
        _finite_cuts(predicted_cut_frequencies, frequency)
        if use_cuts
        else np.asarray([])
    )
    edges = np.concatenate(([frequency[0]], cuts, [frequency[-1]]))
    color_bands = bool(mode_count) and len(edges) - 1 == mode_count
    band_colors = [
        palette[index % len(palette)] if color_bands else "0.45"
        for index in range(len(edges) - 1)
    ]

    time_master = None
    spectrum_master = None
    for column in range(channels):
        for row in range(mode_count + 1):
            axis = figure.add_subplot(grid_spec[row, column], sharex=time_master)
            if time_master is None:
                time_master = axis
            series = observed[column] if row == 0 else modes[column, row - 1]
            color = "black" if row == 0 else palette[(row - 1) % len(palette)]
            axis.plot(time, series, color=color, linewidth=0.8)
            if row == 0 and channels > 1:
                axis.set_title(f"Channel {column}", fontsize=title_fontsize - 2)
            name = "Signal" if row == 0 else f"IMF {row}"
            _style_axis(axis, grid, label_fontsize, name if column == 0 else "")
            if row < mode_count:
                axis.tick_params(labelbottom=False)
        axis = figure.add_subplot(
            grid_spec[spectrum_row, column], sharex=spectrum_master
        )
        if spectrum_master is None:
            spectrum_master = axis
        if true_labels is not None:
            _fill_class_bands(axis, true_labels[column], frequency, palette, origin)
        elif cuts.size:
            for band, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
                axis.axvspan(
                    left, right, color=band_colors[band], alpha=0.35, linewidth=0
                )
        axis.plot(frequency, spectrum[column], color="0.15", linewidth=0.9, zorder=2)
        if cuts.size:
            axis.vlines(
                cuts,
                0.0,
                1.0,
                transform=axis.get_xaxis_transform(),
                colors="black",
                linestyles="--",
                linewidth=1.0,
                label=("true" if predicted.size else "cut") if column == 0 else None,
            )
        if predicted.size:
            axis.vlines(
                predicted,
                0.0,
                1.0,
                transform=axis.get_xaxis_transform(),
                colors="crimson",
                linestyles="-",
                linewidth=1.0,
                label="predicted" if column == 0 else None,
            )
        true_name = "True" if true_labels is not None or compare else "Spectrum"
        _style_axis(axis, grid, label_fontsize, true_name if column == 0 else "")
        if compare:
            axis.tick_params(labelbottom=False)
        else:
            axis.set_xlabel(frequency_label, fontsize=label_fontsize)
        if column == 0 and (cuts.size or predicted.size):
            axis.legend(fontsize=max(label_fontsize - 4, 8), loc="upper right")
        time_axis = figure.axes[column * rows + mode_count]
        time_axis.set_xlabel("Time", fontsize=label_fontsize)
        if forecast is not None:
            predicted_axis = figure.add_subplot(
                grid_spec[spectrum_row + 1, column],
                sharex=spectrum_master,
                sharey=spectrum_master,
            )
            _fill_class_bands(
                predicted_axis, forecast[column], frequency, palette, origin
            )
            predicted_axis.plot(
                frequency, spectrum[column], color="0.15", linewidth=0.9, zorder=2
            )
            _style_axis(
                predicted_axis,
                grid,
                label_fontsize,
                "Predicted" if column == 0 else "",
            )
            predicted_axis.set_xlabel(frequency_label, fontsize=label_fontsize)
    if title:
        figure.suptitle(title, fontsize=title_fontsize)
    return figure
