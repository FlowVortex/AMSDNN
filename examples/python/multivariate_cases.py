"""
Three multivariate cases
========================

Three two-channel records, each one second long at 1024 Hz. Each record is drawn first, with channel 1 above channel 2, and is then decomposed by MEMD, MVMD, and AMSDNN.

PySDKit's MEMD requires at least three channels. These records have two, so that call appends one silent channel and discards it afterwards. The silent channel is not part of the mixture, and MVMD and AMSDNN do not see it. MVMD uses :math:`K = 3`. AMSDNN contributes its six signal slots; its noise slot is left out of the comparison. A mode is kept when its correlation with a component is at least 0.15, and every mode that matches the same component is added. The gray dashed curve is the noise-free component. The numbers on the vertical axis are the channel indices. Every spectrum uses a Hann window.

"""

# %%
import contextlib
import io
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pysdkit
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
LENGTH = 1024
SAMPLING_RATE = float(LENGTH)
NFFT = 8192
METHODS = ("MEMD", "MVMD", "AMSDNN")
COLORS = ("#2166ac", "#1b7837", "#c51b7d")
CHANNEL_COLORS = ("#222222", "#2166ac")
TRUTH_COLOR = "#bdbdbd"
pipeline = AMSDNNPipeline.from_pretrained(MODEL_ID)


def style_axis(axis) -> None:
    axis.tick_params(direction="in", width=0.6, length=3)
    for spine in axis.spines.values():
        spine.set_linewidth(0.6)


def modulus_spectrum(wave: np.ndarray, rate: float):
    values = np.asarray(wave, dtype=np.float64).ravel()
    window = np.hanning(values.size)
    modulus = np.abs(np.fft.rfft(values * window, n=NFFT))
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
    output = pipeline.fit_transform(
        record,
        sampling_rate=SAMPLING_RATE,
        empty_mode_ratio=None,
    )
    imfs = np.asarray(output.imfs)
    if imfs.ndim == 4:
        imfs = imfs[0]
    return np.moveaxis(imfs[..., :-1], -1, 0)


def memd_modes(record: np.ndarray) -> np.ndarray:
    """MEMD modes on the real channels.

    PySDKit refuses fewer than three channels, so a silent channel is appended
    for this call and then discarded.
    """

    record = np.asarray(record, dtype=np.float64)
    channels = record.shape[0]
    padded = record
    if channels < 3:
        padded = np.vstack(
            [record, np.zeros((3 - channels, record.shape[1]), dtype=np.float64)]
        )
    sink = io.StringIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with contextlib.redirect_stdout(sink):
            modes = pysdkit.MEMD(max_iter=80).fit_transform(padded)
    arranged = np.transpose(np.asarray(modes, dtype=np.float64), (0, 2, 1))
    return arranged[:, :channels, :]


def mvmd_modes(record: np.ndarray) -> np.ndarray:
    sink = io.StringIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with contextlib.redirect_stdout(sink):
            modes = pysdkit.MVMD(
                alpha=2000.0,
                K=3,
                tau=0.0,
                init="zero",
                DC=False,
                tol=1e-7,
                max_iter=200,
            ).fit_transform(np.asarray(record, dtype=np.float64))
    return np.transpose(np.asarray(modes, dtype=np.float64), (0, 2, 1))


def plot_mixture(time, mixture, rate, fmax, ticks, marks=()):
    series = np.atleast_2d(np.asarray(mixture, dtype=np.float64))
    figure, axes = plt.subplots(2, 1, figsize=(7.4, 5.0))
    span = max(float(np.max(np.ptp(series, axis=1))), 1e-6)
    gap = 1.35 * span
    for index, channel in enumerate(series):
        axes[0].plot(
            time,
            channel - index * gap,
            color=CHANNEL_COLORS[index % len(CHANNEL_COLORS)],
            linewidth=0.85,
        )
    axes[0].set_yticks([-index * gap for index in range(series.shape[0])])
    axes[0].set_yticklabels([str(index + 1) for index in range(series.shape[0])])
    axes[0].set_xlim(0.0, 1.0)
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel(r"$x(t)$")
    style_axis(axes[0])
    curves = [modulus_spectrum(channel, rate) for channel in series]
    peak = max(float(np.max(modulus)) for _frequency, modulus in curves)
    floor = max(peak * 1e-4, 1e-8)
    for tone in marks:
        axes[1].axvline(tone, color="#d0d0d0", linewidth=0.6, zorder=0)
    for index, (frequency, modulus) in enumerate(curves):
        shown = frequency <= fmax
        axes[1].plot(
            frequency[shown],
            np.maximum(modulus[shown], floor),
            color=CHANNEL_COLORS[index % len(CHANNEL_COLORS)],
            linewidth=0.95,
            label=f"channel {index + 1}",
        )
    axes[1].set_yscale("log")
    axes[1].set_ylim(floor, peak * 3.0)
    axes[1].set_xlim(0.0, fmax)
    axes[1].set_xticks(ticks)
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel(r"$|X(f)|$")
    axes[1].legend(frameon=False, loc="best", fontsize=8)
    style_axis(axes[1])
    figure.tight_layout()
    return figure


def plot_decomposition(time, references, recovered, names, rate, fmax, ticks, marks=()):
    labels = tuple(rf"$u_{index + 1}$" for index in range(len(references)))
    figure = plt.figure(
        figsize=(11.0, 2.35 * (len(references) + 1.15)), layout="constrained"
    )
    grid = figure.add_gridspec(
        len(references) + 1,
        len(names),
        height_ratios=(1.0,) * len(references) + (1.15,),
    )
    for column, name in enumerate(names):
        share_x = None
        for row, reference in enumerate(references):
            axis = figure.add_subplot(grid[row, column], sharex=share_x)
            if share_x is None:
                share_x = axis
            truth = np.atleast_2d(np.asarray(reference, dtype=np.float64))
            estimate = np.atleast_2d(np.asarray(recovered[name][row], dtype=np.float64))
            span = max(
                float(np.max(np.ptp(np.vstack([truth, estimate]), axis=1))),
                1e-6,
            )
            gap = 1.35 * span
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
            axis.set_yticks([-index * gap for index in range(truth.shape[0])])
            if column == 0:
                axis.set_yticklabels(
                    [str(index + 1) for index in range(truth.shape[0])]
                )
                axis.set_ylabel(labels[row])
            else:
                axis.tick_params(labelleft=False)
            axis.set_xlim(0.0, 1.0)
            style_axis(axis)
            if row == 0:
                axis.set_title(name)
            if row == len(references) - 1:
                axis.set_xlabel("Time (s)")
            else:
                axis.tick_params(labelbottom=False)
        spectrum = figure.add_subplot(grid[-1, column])
        for tone in marks:
            spectrum.axvline(tone, color="#d0d0d0", linewidth=0.6, zorder=0)
        drawn = []
        for row, component in enumerate(recovered[name]):
            waves = np.atleast_2d(component)
            moduli = []
            frequency = None
            for wave in waves:
                if np.ptp(wave) <= 1e-8:
                    continue
                frequency, modulus = modulus_spectrum(wave, rate)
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
                zorder=2,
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


# %%
# Phase-shifted tones
# -------------------
#
# No noise is added. Channel 1 carries 2 Hz at phase :math:`\pi/2` and 36 Hz at phase :math:`\pi/3`. Channel 2 carries 24 Hz and the same 36 Hz tone at phase 0. The shared tone has amplitude 2.
#
# .. math::
#
#    \begin{aligned}
#    x_1(t) &= \cos(2\pi 2t + \pi/2) + 2\cos(2\pi 36t + \pi/3), \\
#    x_2(t) &= \cos(2\pi 24t) + 2\cos(2\pi 36t).
#    \end{aligned}
#
# The upper trace is channel 1. The decomposition rows are the 2 Hz term, the 24 Hz term, and the shared 36 Hz term.

# %%
# 2 Hz on channel 1, 24 Hz on channel 2, and a shared 36 Hz tone. No noise.
time = np.arange(LENGTH, dtype=np.float64) / SAMPLING_RATE
phase_references = np.zeros((3, 2, LENGTH), dtype=np.float64)
phase_references[0, 0] = np.cos(2.0 * np.pi * 2.0 * time + np.pi / 2.0)
phase_references[1, 1] = np.cos(2.0 * np.pi * 24.0 * time)
phase_references[2, 0] = 2.0 * np.cos(2.0 * np.pi * 36.0 * time + np.pi / 3.0)
phase_references[2, 1] = 2.0 * np.cos(2.0 * np.pi * 36.0 * time)
phase_mixture = phase_references.sum(axis=0)
phase_signal = plot_mixture(
    time,
    phase_mixture,
    SAMPLING_RATE,
    80.0,
    (0.0, 24.0, 36.0, 60.0, 80.0),
    marks=(2.0, 24.0, 36.0),
)

# %%
# Decomposition of the phase-shifted tones
# ----------------------------------------
#
# Columns are MEMD, MVMD, and AMSDNN. Rows are :math:`u_1` at 2 Hz, :math:`u_2` at 24 Hz, and :math:`u_3` at 36 Hz. A component that does not belong on a channel stays near zero there.

# %%
phase_recovered = {
    "MEMD": collect_components(memd_modes(phase_mixture), phase_references),
    "MVMD": collect_components(mvmd_modes(phase_mixture), phase_references),
    "AMSDNN": collect_components(amsdnn_modes(phase_mixture), phase_references),
}
phase_decomposition = plot_decomposition(
    time,
    phase_references,
    phase_recovered,
    METHODS,
    SAMPLING_RATE,
    80.0,
    (0.0, 24.0, 36.0, 60.0, 80.0),
    marks=(2.0, 24.0, 36.0),
)

# %%
# Nonlinear chirp
# ---------------
#
# The shared term is a cubic-phase chirp. Its instantaneous frequency is :math:`72t^2` Hz, so over this one second it sweeps from 0 Hz to 72 Hz and passes through the 36 Hz tone. White noise with standard deviation 0.1 is added independently on each channel.
#
# .. math::
#
#    \begin{aligned}
#    x_1(t) &= 3\cos(2\pi 2t) + 2\cos(2\pi 36t) + \cos(2\pi 24 t^3) + \eta_1, \\
#    x_2(t) &= 2\cos(2\pi 36t) + \cos(2\pi 24 t^3) + \eta_2, \\
#    f_{\mathrm{inst}}(t) &= 72t^2.
#    \end{aligned}
#
# The decomposition rows are the 2 Hz tone, the chirp, and the 36 Hz tone.

# %%
# 2 Hz on channel 1, a shared cubic chirp, and a shared 36 Hz tone.
time = np.arange(LENGTH, dtype=np.float64) / SAMPLING_RATE
chirp = np.cos(2.0 * np.pi * 24.0 * time**3)
chirp_references = np.zeros((3, 2, LENGTH), dtype=np.float64)
chirp_references[0, 0] = 3.0 * np.cos(2.0 * np.pi * 2.0 * time)
chirp_references[1, 0] = chirp
chirp_references[1, 1] = chirp
chirp_references[2, 0] = 2.0 * np.cos(2.0 * np.pi * 36.0 * time)
chirp_references[2, 1] = 2.0 * np.cos(2.0 * np.pi * 36.0 * time)
chirp_mixture = chirp_references.sum(axis=0) + 0.1 * np.random.default_rng(
    0
).standard_normal((2, LENGTH))
chirp_signal = plot_mixture(
    time,
    chirp_mixture,
    SAMPLING_RATE,
    120.0,
    (0.0, 36.0, 72.0, 120.0),
    marks=(2.0, 36.0),
)

# %%
# Decomposition of the nonlinear chirp
# ------------------------------------
#
# The same three methods. Rows are :math:`u_1` at 2 Hz, :math:`u_2` the cubic chirp, and :math:`u_3` at 36 Hz. The chirp is present on both channels; the 2 Hz tone is present only on channel 1.

# %%
chirp_recovered = {
    "MEMD": collect_components(memd_modes(chirp_mixture), chirp_references),
    "MVMD": collect_components(mvmd_modes(chirp_mixture), chirp_references),
    "AMSDNN": collect_components(amsdnn_modes(chirp_mixture), chirp_references),
}
chirp_decomposition = plot_decomposition(
    time,
    chirp_references,
    chirp_recovered,
    METHODS,
    SAMPLING_RATE,
    120.0,
    (0.0, 36.0, 72.0, 120.0),
    marks=(2.0, 36.0),
)

# %%
# Shared rhythm
# -------------
#
# Both channels carry 2 Hz and 10 Hz. The 10 Hz term is weaker on channel 2 and is shifted by :math:`\pi/4`. Channel 2 also carries 22 Hz. White noise with standard deviation 0.1 is added independently on each channel.
#
# .. math::
#
#    \begin{aligned}
#    x_1(t) &= 0.8\cos(2\pi 2t) + 1.6\cos(2\pi 10t) + \eta_1, \\
#    x_2(t) &= 0.8\cos(2\pi 2t) + 1.1\cos(2\pi 10t + \pi/4) + 0.9\cos(2\pi 22t) + \eta_2.
#    \end{aligned}
#
# The decomposition rows are 2 Hz, 10 Hz, and 22 Hz. The 22 Hz term is zero on channel 1.

# %%
# Shared 2 Hz and 10 Hz, plus a 22 Hz tone on channel 2.
time = np.arange(LENGTH, dtype=np.float64) / SAMPLING_RATE
slow = np.cos(2.0 * np.pi * 2.0 * time)
rhythm_references = np.zeros((3, 2, LENGTH), dtype=np.float64)
rhythm_references[0, 0] = 0.8 * slow
rhythm_references[0, 1] = 0.8 * slow
rhythm_references[1, 0] = 1.6 * np.cos(2.0 * np.pi * 10.0 * time)
rhythm_references[1, 1] = 1.1 * np.cos(2.0 * np.pi * 10.0 * time + np.pi / 4.0)
rhythm_references[2, 1] = 0.9 * np.cos(2.0 * np.pi * 22.0 * time)
rhythm_mixture = rhythm_references.sum(axis=0) + 0.1 * np.random.default_rng(
    1
).standard_normal((2, LENGTH))
rhythm_signal = plot_mixture(
    time,
    rhythm_mixture,
    SAMPLING_RATE,
    50.0,
    (0.0, 2.0, 10.0, 22.0, 50.0),
    marks=(2.0, 10.0, 22.0),
)

# %%
# Decomposition of the shared rhythm
# ----------------------------------
#
# The same three methods. Rows are :math:`u_1` at 2 Hz, :math:`u_2` at 10 Hz, and :math:`u_3` at 22 Hz.

# %%
rhythm_recovered = {
    "MEMD": collect_components(memd_modes(rhythm_mixture), rhythm_references),
    "MVMD": collect_components(mvmd_modes(rhythm_mixture), rhythm_references),
    "AMSDNN": collect_components(amsdnn_modes(rhythm_mixture), rhythm_references),
}
rhythm_decomposition = plot_decomposition(
    time,
    rhythm_references,
    rhythm_recovered,
    METHODS,
    SAMPLING_RATE,
    50.0,
    (0.0, 2.0, 10.0, 22.0, 50.0),
    marks=(2.0, 10.0, 22.0),
)
