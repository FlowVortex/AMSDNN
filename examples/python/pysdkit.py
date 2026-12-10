"""
PySDKit
=======

`PySDKit <https://github.com/wwhenxuan/PySDKit>`_ decomposes non-stationary signals in Python. Each method is a scikit-learn style object: construct it, call ``fit_transform``, and draw the observation together with the modes using ``plot_IMFs``.

The sections below use two records. A three-tone mixture is decomposed by EMD, VMD, and EWT. A three-channel mixture, with one tone shared by every channel, is decomposed by MEMD and MVMD. The spectrum of each record uses a Hann window. In ``plot_IMFs`` the horizontal axis is the sample index.
"""

# %%
import contextlib
import io
import warnings

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from pysdkit import EMD, EWT, MEMD, MVMD, VMD
from pysdkit.plot import plot_IMFs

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
        "figure.dpi": 110,
    }
)

NFFT = 8192
CHANNEL_COLORS = ("#222222", "#2166ac", "#1b7837")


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


def plot_record(time, signal, rate, fmax, ticks):
    """Time on top, Hann modulus underneath. Channels are stacked in time."""

    series = np.atleast_2d(np.asarray(signal, dtype=np.float64))
    figure, axes = plt.subplots(2, 1, figsize=(7.2, 4.8))
    span = max(float(np.max(np.ptp(series, axis=1))), 1e-6)
    gap = 1.35 * span
    for index, channel in enumerate(series):
        axes[0].plot(
            time,
            channel - index * gap,
            color=CHANNEL_COLORS[index % len(CHANNEL_COLORS)],
            linewidth=0.85,
        )
    if series.shape[0] > 1:
        axes[0].set_yticks([-index * gap for index in range(series.shape[0])])
        axes[0].set_yticklabels([str(index + 1) for index in range(series.shape[0])])
    axes[0].set_xlim(0.0, 1.0)
    axes[0].set_xticks((0.0, 0.5, 1.0))
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel(r"$x(t)$")
    style_axis(axes[0])
    curves = [modulus_spectrum(channel, rate) for channel in series]
    peak = max(float(np.max(modulus)) for _frequency, modulus in curves)
    floor = max(peak * 1e-4, 1e-8)
    for index, (frequency, modulus) in enumerate(curves):
        shown = frequency <= fmax
        axes[1].plot(
            frequency[shown],
            np.maximum(modulus[shown], floor),
            color=CHANNEL_COLORS[index % len(CHANNEL_COLORS)],
            linewidth=0.95,
            label=f"channel {index + 1}" if series.shape[0] > 1 else None,
        )
    axes[1].set_yscale("log")
    axes[1].set_ylim(floor, peak * 3.0)
    axes[1].set_xlim(0.0, fmax)
    axes[1].set_xticks(ticks)
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel(r"$|X(f)|$")
    if series.shape[0] > 1:
        axes[1].legend(frameon=False, loc="best", fontsize=8)
    style_axis(axes[1])
    figure.tight_layout()
    return figure


def show_modes(signal: np.ndarray, imfs: np.ndarray, max_imfs: int = -1):
    return plot_IMFs(
        signal,
        imfs,
        max_imfs=max_imfs,
        view="2d",
        return_figure=True,
    )


def occupied(imfs: np.ndarray, minimum: float = 0.02) -> np.ndarray:
    values = np.asarray(imfs, dtype=np.float64)
    span = np.ptp(values.reshape(values.shape[0], -1), axis=1)
    keep = span > minimum * float(np.max(span))
    if not np.any(keep):
        keep[int(np.argmax(span))] = True
    return values[keep]


# %%
# Three tones
# -----------
#
# One second at 1000 Hz:
#
# .. math::
#
#    x(t) = \sin(2\pi 5 t) + 0.7\sin(2\pi 25 t) + 0.45\sin(2\pi 80 t).
#
# The tones are 5 Hz, 25 Hz, and 80 Hz. No noise is added.

# %%
LENGTH = 1000
SAMPLING_RATE = float(LENGTH)
time = np.arange(LENGTH, dtype=np.float64) / SAMPLING_RATE
mixture = (
    np.sin(2.0 * np.pi * 5.0 * time)
    + 0.7 * np.sin(2.0 * np.pi * 25.0 * time)
    + 0.45 * np.sin(2.0 * np.pi * 80.0 * time)
)
tone_figure = plot_record(
    time,
    mixture,
    SAMPLING_RATE,
    150.0,
    (0.0, 5.0, 25.0, 80.0, 150.0),
)

# %%
# EMD
# ---
#
# ``EMD().fit_transform(x, max_imfs=3)`` sifts three intrinsic mode functions. When the residue is not zero, PySDKit appends it, so the last row is that residue.

# %%
emd_imfs = np.asarray(EMD().fit_transform(mixture, max_imfs=3), dtype=np.float64)
print("EMD", emd_imfs.shape)
emd_figure = show_modes(mixture, emd_imfs)

# %%
# VMD
# ---
#
# VMD estimates :math:`K = 3` band-limited modes jointly. The bandwidth penalty is :math:`\alpha = 2000` and the dual ascent step :math:`\tau` stays at 0.

# %%
vmd_imfs = np.asarray(
    VMD(alpha=2000, K=3, tau=0.0, tol=1e-7).fit_transform(mixture),
    dtype=np.float64,
)
print("VMD", vmd_imfs.shape)
vmd_figure = show_modes(mixture, vmd_imfs)

# %%
# EWT
# ---
#
# The empirical wavelet transform splits the Fourier axis at detected boundaries and builds one filter per interval. The detector keeps the :math:`K - 1` largest spectral peaks, so :math:`K = 4` places a boundary between each of 5 Hz, 25 Hz, and 80 Hz. Spectral smoothing is left off; a moving average would turn the three lines into extra local peaks. The lowest row is the band below the first boundary.

# %%
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    ewt_imfs = np.asarray(EWT(K=4, reg="none").fit_transform(mixture), dtype=np.float64)
print("EWT", ewt_imfs.shape)
ewt_figure = show_modes(mixture, ewt_imfs)

# %%
# Three channels
# --------------
#
# The same second, now with three channels. Every channel carries 36 Hz, and each channel adds one private tone:
#
# .. math::
#
#    \begin{aligned}
#    x_1(t) &= \cos(2\pi 2 t) + \cos(2\pi 36 t), \\
#    x_2(t) &= \cos(2\pi 24 t) + \cos(2\pi 36 t), \\
#    x_3(t) &= \cos(2\pi 80 t) + \cos(2\pi 36 t).
#    \end{aligned}

# %%
channels = np.vstack(
    [
        np.cos(2.0 * np.pi * 2.0 * time) + np.cos(2.0 * np.pi * 36.0 * time),
        np.cos(2.0 * np.pi * 24.0 * time) + np.cos(2.0 * np.pi * 36.0 * time),
        np.cos(2.0 * np.pi * 80.0 * time) + np.cos(2.0 * np.pi * 36.0 * time),
    ]
)
channel_figure = plot_record(
    time,
    channels,
    SAMPLING_RATE,
    120.0,
    (0.0, 2.0, 24.0, 36.0, 80.0, 120.0),
)

# %%
# MEMD
# ----
#
# Multivariate EMD projects the record along several directions and sifts one set of modes for every channel. PySDKit requires at least three channels. The printed shape is the full return value. Modes whose range is below 10% of the largest mode are left out of the figure.

# %%
sink = io.StringIO()
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    with contextlib.redirect_stdout(sink):
        memd_imfs = np.asarray(
            MEMD(max_iter=80).fit_transform(channels), dtype=np.float64
        )
print("MEMD", memd_imfs.shape)
memd_figure = show_modes(channels, occupied(memd_imfs, minimum=0.1))

# %%
# MVMD
# ----
#
# Multivariate VMD keeps one mode index aligned across channels. :math:`K = 4` leaves room for the shared 36 Hz tone and the three private tones. The bandwidth penalty is :math:`\alpha = 2000`.

# %%
mvmd_imfs = np.asarray(
    MVMD(alpha=2000, K=4, tau=0.0, init="uniform").fit_transform(channels),
    dtype=np.float64,
)
print("MVMD", mvmd_imfs.shape)
mvmd_figure = show_modes(channels, mvmd_imfs)
