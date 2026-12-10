r"""
Amplitude and frequency modulation
==================================

The mixture is the IDSD example on :math:`[0, 1)` at 1024 Hz:


.. math::

   x(t) = (0.01 + 0.04t)\cos(2\pi 180 t) + 0.3\cos(2\pi(50t + 300)t) + \eta.


The first term is a 180 Hz tone whose amplitude grows from 0.01 to 0.05. The second is a chirp whose instantaneous frequency runs from 300 Hz to 400 Hz. :math:`\eta` is white Gaussian noise with standard deviation 0.05.
"""

# %%
import contextlib
import io
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager


def repository_root() -> Path:
    starts = [Path.cwd().resolve()]
    script = Path(sys.argv[0]).resolve()
    starts.append(script if script.is_dir() else script.parent)
    seen = set()
    for start in starts:
        for candidate in (start, *start.parents):
            if candidate in seen:
                continue
            seen.add(candidate)
            if (candidate / "src" / "amsdnn").is_dir():
                return candidate
    raise FileNotFoundError("repository root was not found")


ROOT = repository_root()
sys.path.insert(0, str(ROOT / "src"))

from amsdnn.pipeline import AMSDNNPipeline

available = {font.name for font in font_manager.fontManager.ttflist}
plt.rcParams.update(
    {
        "font.family": "Times New Roman" if "Times New Roman" in available else "serif",
        "mathtext.fontset": "stix",
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.linewidth": 0.6,
    }
)

MODEL_ID = "FlowVortex/AMSDNN"
NFFT = 8192
COLORS = ("#2166ac", "#1b7837", "#c51b7d")
TRUTH_COLOR = "#bdbdbd"
pipeline = AMSDNNPipeline.from_pretrained(MODEL_ID)


def style_axis(axis) -> None:
    axis.tick_params(direction="in", width=0.6, length=3)
    for spine in axis.spines.values():
        spine.set_linewidth(0.6)


def modulus_spectrum(wave: np.ndarray, rate: float, window: bool = False):
    values = np.asarray(wave, dtype=np.float64).ravel()
    if window:
        values = values * np.hanning(values.size)
    modulus = np.abs(np.fft.rfft(values, n=NFFT))
    frequency = np.fft.rfftfreq(NFFT, d=1.0 / rate)
    return frequency, modulus


def _correlation(mode: np.ndarray, reference: np.ndarray) -> float:
    mode = np.asarray(mode, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if mode.ndim == 1:
        if np.ptp(mode) <= 1e-8 or np.ptp(reference) <= 1e-8:
            return 0.0
        score = float(np.corrcoef(mode, reference)[0, 1])
        return 0.0 if not np.isfinite(score) else abs(score)
    active = np.ptp(reference, axis=1) > 1e-8
    if not np.any(active):
        return 0.0
    scores = [
        _correlation(mode[index], reference[index]) for index in np.flatnonzero(active)
    ]
    return float(np.mean(scores))


def _align(mode: np.ndarray, reference: np.ndarray) -> np.ndarray:
    sign = 1.0 if float(np.sum(mode * reference)) >= 0.0 else -1.0
    return sign * np.asarray(mode, dtype=np.float64)


def collect_components(
    modes: np.ndarray, references: np.ndarray, minimum: float = 0.15
):
    """Add every occupied mode to the reference it matches, or drop it."""

    rows = [np.asarray(mode, dtype=np.float64) for mode in modes]
    span = np.array([np.ptp(row) for row in rows])
    limit = 0.01 * float(np.max(span)) if span.size else 0.0
    groups = [[] for _ in range(len(references))]
    for row, width in zip(rows, span):
        if width <= limit:
            continue
        scores = [_correlation(row, reference) for reference in references]
        index = int(np.argmax(scores))
        if scores[index] < minimum:
            continue
        groups[index].append(_align(row, references[index]))
    collected = []
    for group, reference in zip(groups, references):
        if group:
            collected.append(np.sum(group, axis=0))
        else:
            collected.append(np.zeros_like(reference, dtype=np.float64))
    return collected


def amsdnn_modes(signal: np.ndarray) -> np.ndarray:
    record = np.asarray(signal, dtype=np.float64)
    if record.ndim == 1:
        record = record.reshape(1, -1)
    output = pipeline.fit_transform(
        record,
        sampling_rate=SAMPLING_RATE,
        empty_mode_ratio=None,
    )
    imfs = np.asarray(output.imfs)
    if imfs.ndim == 4:
        imfs = imfs[0]
    modes = np.moveaxis(imfs[..., :-1], -1, 0)
    if modes.shape[1] == 1:
        return modes[:, 0, :]
    return modes


def plot_mixture(time, mixture, rate, fmax, ticks, window=False):
    frequency, modulus = modulus_spectrum(
        mixture if np.asarray(mixture).ndim == 1 else mixture[0],
        rate,
        window=window,
    )
    figure, axes = plt.subplots(2, 1, figsize=(7.2, 4.8))
    series = np.atleast_2d(np.asarray(mixture, dtype=np.float64))
    span = float(np.max(np.ptp(series, axis=1)))
    gap = 1.35 * span if span > 0.0 else 1.0
    for index, channel in enumerate(series):
        axes[0].plot(time, channel - index * gap, color="#222222", linewidth=0.8)
    axes[0].set_xlim(float(time[0]), float(time[-1]))
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel(r"$f(t)$")
    style_axis(axes[0])
    curves = []
    if series.shape[0] == 1:
        curves.append((frequency, modulus))
    else:
        for channel in series:
            curves.append(modulus_spectrum(channel, rate, window=window))
    peak = max(float(np.max(modulus)) for _frequency, modulus in curves)
    floor = max(peak * 1e-4, 1e-8)
    for curve_frequency, curve_modulus in curves:
        shown = curve_frequency <= fmax
        axes[1].plot(
            curve_frequency[shown],
            np.maximum(curve_modulus[shown], floor),
            color="#222222",
            linewidth=0.9,
            alpha=0.8 if series.shape[0] > 1 else 1.0,
        )
    axes[1].set_yscale("log")
    axes[1].set_ylim(floor, peak * 3.0)
    axes[1].set_xlim(0.0, fmax)
    axes[1].set_xticks(ticks)
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel(r"$|X(f)|$")
    style_axis(axes[1])
    figure.tight_layout()
    return figure


def plot_decomposition(
    time, references, recovered, names, rate, fmax, ticks, window=False
):
    labels = tuple(rf"$u_{index + 1}$" for index in range(len(references)))
    figure = plt.figure(figsize=(10.6, 2.05 * (len(references) + 1.05)))
    grid = figure.add_gridspec(
        len(references) + 1,
        len(names),
        height_ratios=(1.0,) * len(references) + (1.15,),
        hspace=0.32,
        wspace=0.16,
    )
    time_axes = [None] * len(references)
    for column, name in enumerate(names):
        share_x = None
        for row, reference in enumerate(references):
            axis = figure.add_subplot(grid[row, column], sharex=share_x)
            if share_x is None:
                share_x = axis
            if time_axes[row] is None:
                time_axes[row] = axis
            truth = np.atleast_2d(reference)
            estimate = np.atleast_2d(recovered[name][row])
            span = max(float(np.max(np.ptp(truth, axis=1))), 1e-6)
            gap = 1.45 * span
            for index in range(truth.shape[0]):
                axis.plot(
                    time,
                    truth[index] - index * gap,
                    color=TRUTH_COLOR,
                    linewidth=1.15,
                    linestyle=(0, (3, 1.4)),
                    zorder=1,
                )
                axis.plot(
                    time,
                    estimate[index] - index * gap,
                    color=COLORS[row],
                    linewidth=1.0,
                    zorder=2,
                )
            axis.set_xlim(float(time[0]), float(time[-1]))
            style_axis(axis)
            if column == 0:
                axis.set_ylabel(labels[row])
            else:
                axis.tick_params(labelleft=False)
            if row == 0:
                axis.set_title(name)
            if row == len(references) - 1:
                axis.set_xlabel("Time (s)")
            else:
                axis.tick_params(labelbottom=False)
        spectrum = figure.add_subplot(grid[-1, column])
        drawn = []
        for row, component in enumerate(recovered[name]):
            waves = np.atleast_2d(component)
            moduli = []
            frequency = None
            for wave in waves:
                if np.ptp(wave) <= 1e-8:
                    continue
                frequency, modulus = modulus_spectrum(wave, rate, window=window)
                moduli.append(modulus)
            if not moduli:
                continue
            drawn.append(
                (
                    frequency,
                    np.mean(moduli, axis=0),
                    COLORS[row],
                    labels[row] if column == 0 else None,
                )
            )
        peak = max(
            (float(np.max(modulus)) for _frequency, modulus, _color, _label in drawn),
            default=1.0,
        )
        floor = max(peak * 1e-4, 1e-8)
        for frequency, modulus, color, label in drawn:
            shown = frequency <= fmax
            spectrum.plot(
                frequency[shown],
                np.maximum(modulus[shown], floor),
                color=color,
                linewidth=1.05,
                label=label,
            )
        spectrum.set_yscale("log")
        spectrum.set_ylim(floor, peak * 3.0)
        spectrum.set_xlim(0.0, fmax)
        spectrum.set_xticks(ticks)
        spectrum.set_xlabel("Frequency (Hz)")
        style_axis(spectrum)
        if column == 0:
            spectrum.set_ylabel(r"$|X(f)|$")
            spectrum.legend(frameon=False, loc="best", fontsize=8)
        else:
            spectrum.tick_params(labelleft=False)
    return figure


import pysdkit
from amsdnn.utils.examples import idsd_signal_1

LENGTH = 1024
DURATION = 1.0
SAMPLING_RATE = float(LENGTH) / DURATION
FMAX = 450.0
TICKS = (0.0, 180.0, 300.0, 400.0)
time, mixture, references, _noise = idsd_signal_1(
    seq_length=LENGTH,
    T=DURATION,
    noise_std=0.05,
    seed=0,
)

# %%
# The mixture
# -----------
#
# The upper row is the waveform. The lower row is the modulus of a zero-padded real FFT, on a logarithmic scale, out to 450 Hz.

# %%
signal_figure = plot_mixture(time, mixture, SAMPLING_RATE, FMAX, TICKS)

# %%
# Two components
# --------------
#
# AMSDNN, EMD, and VMD each return the growing tone and the chirp. AMSDNN adds the signal slots that belong to one component and leaves the noise slot out. EMD keeps two IMFs. VMD uses :math:`K = 2`. In the time rows the gray dashed line is the noise-free component. The bottom row is the spectrum of the two estimates.


# %%
def emd_modes(signal: np.ndarray) -> np.ndarray:
    model = pysdkit.EMD(max_imfs=2)
    model.fit_transform(np.asarray(signal, dtype=np.float64).ravel())
    imfs = np.atleast_2d(np.asarray(model.imfs, dtype=np.float64))
    residue = np.asarray(model.residue, dtype=np.float64).reshape(1, -1)
    return np.vstack([imfs, residue])


def vmd_modes(signal: np.ndarray) -> np.ndarray:
    return np.asarray(
        pysdkit.VMD(
            alpha=2000,
            K=2,
            tau=0.0,
            init="uniform",
            DC=False,
            max_iter=500,
        ).fit_transform(np.asarray(signal, dtype=np.float64).ravel()),
        dtype=np.float64,
    )


names = ("AMSDNN", "EMD", "VMD")
recovered = {
    "AMSDNN": collect_components(amsdnn_modes(mixture), references),
    "EMD": collect_components(emd_modes(mixture), references),
    "VMD": collect_components(vmd_modes(mixture), references),
}
decomposition_figure = plot_decomposition(
    time, references, recovered, names, SAMPLING_RATE, FMAX, TICKS
)
